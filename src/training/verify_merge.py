"""
Does the merged bf16 checkpoint behave like base + adapter?

Why this exists: merge_adapter.py proves the merge arithmetic module by module (the delta
W' - W matches scale * B @ A up to bf16 rounding). That says the weights are right, not
that the model is. This script measures behaviour, with two independent checks:

Check 1  --logits    teacher-forced next-token logits, bf16, no quantisation.
    For each eval question the sequence is [chat prompt] + [the tuned model's reference
    answer]. One forward pass gives, at every answer position, the distribution over the
    next token. We compute it for (a) bf16 base + PeftModel adapter (the "true" tuned
    model, adapter applied as a separate low-rank branch, no rounding of the update) and
    (b) the merged bf16 checkpoint (update folded into W and rounded once to bf16), then
    compare the two. Teacher forcing removes the compounding of generation: a single
    early disagreement cannot change every later token, so every position is an
    independent measurement.

Check 2  --generate  greedy NF4 generation from the merged checkpoint.
    This is a preview of what a coarse quantiser does to the update. The delta is only
    ~1% of ||W||, and NF4 (4-bit) steps are far bigger than the delta on many weights, so
    NF4(W + delta) is NOT NF4(W) + delta: some of the update will be rounded away or
    pushed across a bin edge. The reference is benchmarks/ablation_rag.json, which holds
    the NF4 base + adapter answers (the adapter was trained on top of NF4 weights).
    FP8 in TensorRT-LLM later is the same kind of question. This check has no PASS
    threshold, it reports: identical answers, first divergence, and whether the tuned
    model's signature string (colcon-common-extensions) survives.

Memory plan (RTX 5070 Ti 16 GB, ~13 GB free RAM): a bf16 8B model is ~16 GB, so check 1
loads with device_map="auto" and max_memory={0: 13GiB, cpu: 24GiB}; the overflow layers
sit in CPU RAM and are streamed to the GPU by accelerate hooks. Models are loaded one at
a time and fully freed (del, gc, empty_cache) before the next load.

Run:
    python src/training/verify_merge.py --logits
    python src/training/verify_merge.py --generate
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

try:  # optional: only used for memory reporting
    import psutil
except ImportError:  # pragma: no cover
    psutil = None

DEFAULT_MERGED = "D:/llm/merged/llama3-8b-ros2-bf16"
DEFAULT_BASE = "NousResearch/Meta-Llama-3-8B-Instruct"
DEFAULT_ADAPTER = "adapter/qlora-ros2/best"
DEFAULT_REFERENCE = "benchmarks/ablation_rag.json"
DEFAULT_OUT = "benchmarks/merge_verification.json"

MAX_MEMORY = {0: "13GiB", "cpu": "24GiB"}
# accelerate wants a disk folder for the offload bookkeeping even when the overflow lives in
# CPU RAM (PeftModel.from_pretrained re-dispatches the model and raises without one).
OFFLOAD_DIR = "D:/llm/offload"
MIN_FREE_RAM_GB = 6.0
SIGNATURE = "colcon-common-extensions"
TOP_K = 5

# PASS thresholds for check 1. These are judgement calls, not standards. Reasoning: the
# merged update is rounded to bf16, which loses roughly 15% of a ~1% update (rounding
# loss measured per module in merge_adapter.py), i.e. the merged model differs from
# base+adapter by well under 1% of the weights' norm in a random-ish direction. Such
# noise should flip an argmax only where the top two logits are nearly tied, which is
# rare in a short, fairly deterministic answer: so require >= 98% top-1 agreement. The
# mean KL averages over positions where the distributions are mostly near-identical;
# 0.01 nats is small next to the typical entropy of an LLM next-token distribution.
TOP1_MIN = 0.98
KL_MEAN_MAX = 0.01


# ---------------------------------------------------------------------------
# Metric math (pure torch, CPU-testable)
# ---------------------------------------------------------------------------

def topk_overlap(la: torch.Tensor, lb: torch.Tensor, k: int = TOP_K) -> torch.Tensor:
    """Per position |top-k(a) ∩ top-k(b)| / k for logits shaped [n, vocab]."""
    ia = la.topk(k, dim=-1).indices          # [n, k]
    ib = lb.topk(k, dim=-1).indices
    hits = (ia.unsqueeze(2) == ib.unsqueeze(1)).any(dim=2)  # [n, k]: a's id found in b
    return hits.sum(dim=1).float() / k


def kl_from_logits(la: torch.Tensor, lb: torch.Tensor) -> torch.Tensor:
    """Per position KL(p_a || p_b) in nats, computed in fp32 from raw logits."""
    lpa = torch.log_softmax(la.float(), dim=-1)
    lpb = torch.log_softmax(lb.float(), dim=-1)
    return (lpa.exp() * (lpa - lpb)).sum(dim=-1)


def compare_logits(la: torch.Tensor, lb: torch.Tensor, teacher: torch.Tensor) -> dict:
    """All check-1 metrics for one set of answer positions (shapes [n, vocab], [n])."""
    kl = kl_from_logits(la, lb)
    pa, pb = la.argmax(dim=-1), lb.argmax(dim=-1)
    return {
        "n_positions": int(la.shape[0]),
        "top1_agreement": float((pa == pb).float().mean()),
        "top5_overlap": float(topk_overlap(la, lb).mean()),
        "kl_mean": float(kl.mean()),
        "kl_max": float(kl.max()),
        "max_abs_logit_diff": float((la.float() - lb.float()).abs().max()),
        "teacher_top1_a": float((pa == teacher).float().mean()),
        "teacher_top1_b": float((pb == teacher).float().mean()),
    }


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def free_ram_gb() -> float | None:
    return psutil.virtual_memory().available / 1e9 if psutil else None


def require_ram(label: str) -> None:
    free = free_ram_gb()
    if free is None:
        print(f"[RAM] before {label}: psutil missing, cannot check")
        return
    print(f"[RAM] before {label}: free={free:.1f} GB")
    if free < MIN_FREE_RAM_GB:
        sys.exit(f"[ABORT] only {free:.1f} GB RAM free before {label}; need >= "
                 f"{MIN_FREE_RAM_GB} GB. Close other programs and retry.")


def free_model() -> None:
    """Call after `del model`: collect, then return cached CUDA blocks (else next load OOMs)."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def env_info() -> dict:
    info = {"torch": torch.__version__, "python": sys.version.split()[0]}
    if torch.cuda.is_available():
        info["gpu"] = torch.cuda.get_device_name(0)
    for name in ("transformers", "peft", "bitsandbytes", "accelerate"):
        try:
            info[name] = __import__(name).__version__
        except Exception:                        # noqa: BLE001 - report, don't crash
            info[name] = "unavailable"
    return info


def load_reference(path: str) -> list[dict]:
    """[{question, answer, new_tokens}] from the NF4 + adapter ('tuned') runs."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return [{"question": e["question"],
             "answer": e["runs"]["tuned"]["answer"],
             "new_tokens": e["runs"]["tuned"]["new_tokens"]}
            for e in data["questions"]]


def build_sequences(tok, reference: list[dict], max_new_tokens: int = 150) -> list[dict]:
    """
    Per question: prompt ids (chat template, generation prompt) + answer ids.

    The reference run stopped on <|eot_id|> (new_tokens < max_new_tokens), and the
    decoded text drops that special token, so it is appended again: the model's
    "stop here" prediction is part of its behaviour and is worth comparing.
    """
    from src.rag.pipeline import build_messages

    eot = tok.convert_tokens_to_ids("<|eot_id|>")
    seqs = []
    for r in reference:
        enc = tok.apply_chat_template(build_messages(r["question"], None),
                                      add_generation_prompt=True, return_dict=True,
                                      return_tensors="pt")
        prompt = enc["input_ids"][0].tolist()
        answer = tok(r["answer"].strip(), add_special_tokens=False)["input_ids"]
        if r["new_tokens"] < max_new_tokens:
            answer = answer + [eot]
        seqs.append({"question": r["question"], "prompt_ids": prompt, "answer_ids": answer})
    return seqs


def answer_logits(model, seqs: list[dict]) -> list[torch.Tensor]:
    """fp32 CPU logits [n_answer, vocab] at the positions that predict each answer token."""
    out = []
    for s in seqs:
        ids = torch.tensor([s["prompt_ids"] + s["answer_ids"]], device="cuda:0")
        t0 = time.perf_counter()
        with torch.inference_mode():
            logits = model(input_ids=ids).logits[0]
        torch.cuda.synchronize()
        print(f"[FWD] one pass, {ids.shape[1]} tokens: wall={time.perf_counter() - t0:.1f}s")
        p, n = len(s["prompt_ids"]), len(s["answer_ids"])
        out.append(logits[p - 1:p - 1 + n].float().cpu())
        del logits
    return out


def load_bf16_offload(path: str):
    from transformers import AutoModelForCausalLM
    return AutoModelForCausalLM.from_pretrained(
        path, dtype=torch.bfloat16, device_map="auto", max_memory=MAX_MEMORY,
        offload_folder=OFFLOAD_DIR, attn_implementation="sdpa")


def timed_load(label: str, fn):
    """Run fn() with RAM guard, peak-memory reset and wall-time print."""
    require_ram(label)
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    obj = fn()
    sec = time.perf_counter() - t0
    peak = torch.cuda.max_memory_allocated() / 1e9
    print(f"[LOAD] {label}: wall={sec:.1f}s peak_gpu={peak:.2f} GB "
          f"free_ram_after={free_ram_gb() or float('nan'):.1f} GB")
    return obj, {"load_seconds": round(sec, 1), "peak_gpu_gb_after_load": round(peak, 2)}


# ---------------------------------------------------------------------------
# Check 1
# ---------------------------------------------------------------------------

def run_logits(args, reference: list[dict]) -> dict:
    from peft import PeftModel
    from transformers import AutoTokenizer

    tok_b = AutoTokenizer.from_pretrained(args.base)
    tok_m = AutoTokenizer.from_pretrained(args.merged)
    seqs = build_sequences(tok_m, reference)
    same_tok = seqs == build_sequences(tok_b, reference)
    print(f"[{'PASS' if same_tok else 'FAIL'}] base and merged tokenizers give identical ids")
    for s in seqs:
        print(f"[SEQ] prompt={len(s['prompt_ids'])} answer={len(s['answer_ids'])} "
              f"{s['question']}")

    # (a) base bf16 + adapter
    def load_a():
        base = load_bf16_offload(args.base)
        m = PeftModel.from_pretrained(base, args.adapter, offload_dir=OFFLOAD_DIR)
        return m.eval()

    model, mem_a = timed_load("base bf16 + adapter", load_a)
    t0 = time.perf_counter()
    logits_a = answer_logits(model, seqs)
    mem_a["forward_seconds"] = round(time.perf_counter() - t0, 1)
    mem_a["peak_gpu_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    print(f"[FWD] base+adapter: wall={mem_a['forward_seconds']}s "
          f"peak_gpu={mem_a['peak_gpu_gb']} GB")
    del model
    free_model()

    # (b) merged bf16
    model, mem_b = timed_load("merged bf16", lambda: load_bf16_offload(args.merged).eval())
    t0 = time.perf_counter()
    logits_b = answer_logits(model, seqs)
    mem_b["forward_seconds"] = round(time.perf_counter() - t0, 1)
    mem_b["peak_gpu_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    print(f"[FWD] merged: wall={mem_b['forward_seconds']}s peak_gpu={mem_b['peak_gpu_gb']} GB")
    del model
    free_model()

    per_q = []
    for s, la, lb in zip(seqs, logits_a, logits_b):
        teacher = torch.tensor(s["answer_ids"])
        m = compare_logits(la, lb, teacher)
        per_q.append({"question": s["question"], **m})
        print(f"[LOGITS] n={m['n_positions']:3d} top1_agree={m['top1_agreement']:.3f} "
              f"top5_overlap={m['top5_overlap']:.3f} kl_mean={m['kl_mean']:.5f} "
              f"kl_max={m['kl_max']:.5f} max|dlogit|={m['max_abs_logit_diff']:.3f} "
              f"teacher_a={m['teacher_top1_a']:.3f} teacher_b={m['teacher_top1_b']:.3f} "
              f"| {s['question']}")

    pooled = compare_logits(torch.cat(logits_a), torch.cat(logits_b),
                            torch.cat([torch.tensor(s["answer_ids"]) for s in seqs]))
    print(f"[LOGITS] POOLED n_positions={pooled['n_positions']} "
          f"top1_agreement={pooled['top1_agreement']:.4f} "
          f"top5_overlap={pooled['top5_overlap']:.4f} "
          f"kl_mean={pooled['kl_mean']:.5f} kl_max={pooled['kl_max']:.5f} "
          f"max_abs_logit_diff={pooled['max_abs_logit_diff']:.3f}")
    print(f"[LOGITS] teacher-token top-1: base+adapter={pooled['teacher_top1_a']:.4f} "
          f"merged={pooled['teacher_top1_b']:.4f}")
    ok1 = pooled["top1_agreement"] >= TOP1_MIN
    ok2 = pooled["kl_mean"] < KL_MEAN_MAX
    print(f"[{'PASS' if ok1 else 'FAIL'}] top-1 agreement {pooled['top1_agreement']:.4f} "
          f">= {TOP1_MIN}")
    print(f"[{'PASS' if ok2 else 'FAIL'}] mean KL {pooled['kl_mean']:.5f} < {KL_MEAN_MAX}")

    return {"pooled": pooled, "per_question": per_q, "tokenizers_identical": same_tok,
            "thresholds": {"top1_min": TOP1_MIN, "kl_mean_max": KL_MEAN_MAX},
            "pass": bool(ok1 and ok2 and same_tok),
            "memory": {"base_plus_adapter": mem_a, "merged": mem_b,
                       "max_memory": {str(k): v for k, v in MAX_MEMORY.items()},
                       "offload_dir": OFFLOAD_DIR}}


# ---------------------------------------------------------------------------
# Check 2
# ---------------------------------------------------------------------------

def run_generate(args, reference: list[dict]) -> dict:
    from src.rag.pipeline import (
        PipelineConfig,
        _first_divergence,
        build_messages,
        generate,
        load_model,
    )

    cfg = PipelineConfig(model_name=args.merged, adapter_dir=None,
                         compute_dtype="fp16", max_new_tokens=150)
    (model, tok), mem = timed_load("merged NF4 (fp16 compute)", lambda: load_model(cfg))

    rows, n_ident = [], 0
    for i, r in enumerate(reference, start=1):
        g = generate(model, tok, build_messages(r["question"], None), cfg.max_new_tokens)
        ident = g["answer"].strip() == r["answer"].strip()
        n_ident += int(ident)
        div = None if ident else _first_divergence(tok, r["answer"], g["new_ids"])
        has_sig = SIGNATURE in g["answer"]
        ref_sig = SIGNATURE in r["answer"]
        print(f"\n[Q {i}/{len(reference)}] {r['question']}")
        print("    " + g["answer"].strip().replace("\n", "\n    "))
        print(f"[GEN] identical_to_reference={ident} first_divergence_token={div} "
              f"new_tokens={g['new_tokens']} (ref {r['new_tokens']}) "
              f"contains_{SIGNATURE}={has_sig} (ref {ref_sig})")
        rows.append({"question": r["question"], "answer": g["answer"],
                     "reference_answer": r["answer"], "identical": ident,
                     "first_divergence_token": div, "new_tokens": g["new_tokens"],
                     "reference_new_tokens": r["new_tokens"],
                     "contains_signature": has_sig, "reference_contains_signature": ref_sig})

    mem["peak_gpu_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    mean_new = sum(x["new_tokens"] for x in rows) / len(rows)
    mean_ref = sum(x["reference_new_tokens"] for x in rows) / len(rows)
    sig_rows = [x for x in rows if x["reference_contains_signature"]]
    sig_kept = sum(x["contains_signature"] for x in sig_rows)
    print(f"\n[GEN] SUMMARY identical={n_ident}/{len(rows)} "
          f"mean_new_tokens merged={mean_new:.1f} reference={mean_ref:.1f} "
          f"signature_{SIGNATURE} kept in {sig_kept}/{len(sig_rows)} "
          f"reference answers that contain it; peak_gpu={mem['peak_gpu_gb']} GB")
    del model, tok
    free_model()
    return {"identical": n_ident, "n": len(rows), "mean_new_tokens": mean_new,
            "reference_mean_new_tokens": mean_ref, "signature_kept": sig_kept,
            "signature_reference_count": len(sig_rows), "questions": rows,
            "memory": mem, "compute_dtype": "fp16", "max_new_tokens": cfg.max_new_tokens}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--merged", default=DEFAULT_MERGED)
    ap.add_argument("--adapter", default=DEFAULT_ADAPTER)
    ap.add_argument("--base", default=DEFAULT_BASE)
    ap.add_argument("--reference", default=DEFAULT_REFERENCE,
                    help="ablation_rag.json; runs.tuned.answer is the reference answer")
    ap.add_argument("--logits", action="store_true", help="check 1: teacher-forced logits")
    ap.add_argument("--generate", action="store_true", help="check 2: greedy NF4 generation")
    ap.add_argument("--out", default=DEFAULT_OUT)
    args = ap.parse_args()
    if not args.logits and not args.generate:
        args.logits = args.generate = True
    if not torch.cuda.is_available():
        sys.exit("[ABORT] CUDA is required (offloaded bf16 forward and bitsandbytes NF4)")

    reference = load_reference(args.reference)
    print(f"[REF] {len(reference)} questions from {args.reference}")

    out_path = Path(args.out)
    results = {}
    if out_path.exists():  # accumulate: --logits and --generate may be run separately
        results = json.loads(out_path.read_text(encoding="utf-8"))
    results["environment"] = env_info()
    results["merged"] = args.merged

    if args.logits:
        results["logits"] = run_logits(args, reference)
    if args.generate:
        results["generate"] = run_generate(args, reference)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[SAVE] {out_path}")


if __name__ == "__main__":
    main()
