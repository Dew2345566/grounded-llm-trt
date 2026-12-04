"""
Phase 3, Stage 3 — Retrieval -> prompt -> generation, and the 2x2 ablation.

What this module is for
-----------------------
The project's claim is "fine-tuning teaches form, retrieval supplies facts".
That is a claim about two independent switches, so it needs a 2x2 table, not a
before/after pair:

                      no context        + retrieved context
    base model        base              base_rag
    + LoRA adapter    tuned             tuned_rag

Every cell uses the same questions, the same system prompt, the same greedy
decoding and the same 4-bit weights. The only things that change are (a)
whether the adapter is active and (b) whether the user turn carries excerpts.
Changing anything else would make the cells incomparable.

One model load, two behaviours
------------------------------
The base cells reuse the adapter-wrapped model inside
`model.disable_adapter()`. LoRA computes y = Wx + (alpha/r) * B(A(x)); disabling
the adapter skips the second term, so what is left is the frozen 4-bit base
weights. That is cheaper than loading 8B parameters twice and guarantees both
cells share identical quantised weights.

Why the no-context prompt must match Session 9 byte for byte
------------------------------------------------------------
The "no context" cells are only comparable with the earlier base-vs-tuned
ablation if the prompt is the same string. So `build_messages` with no context
returns the training system prompt plus the bare question, and `--compare`
checks the new output against benchmarks/ablation_base_vs_tuned.json. Session 9
ran on a T4 with fp16 compute; this machine can use bf16 (or fp16 via
--compute-dtype). A mismatch is not necessarily a bug: 4-bit matmuls in a
different GPU architecture can flip an argmax late in a sequence. That is why
the first diverging token index is printed — a divergence at token 3 and one
at token 140 mean very different things.

Groundedness: a cheap, literal check
------------------------------------
The failure being tested is the model inventing a package name. So every code
span in the answer (fenced lines and `inline`) is checked for appearing
*verbatim* in the retrieved context. This is deliberately strict and
under-counts (a correct paraphrased command is "ungrounded"), but it is
mechanical, it needs no judge model, and it directly measures copying.

tok/s is not a benchmark
------------------------
The speeds printed here come from 4-bit bitsandbytes at batch 1 with no warmup.
They exist to spot gross problems (RAG prompts being much slower to prefill).
Phase 4 measures throughput and TTFT properly.

Heavy libraries (transformers, peft, bitsandbytes) are imported inside
functions so the pure-text helpers and their tests run on a CPU-only machine.

Run:
    python src/rag/pipeline.py --compare
    python src/rag/pipeline.py --question "How do I install colcon on Ubuntu?"
"""

from __future__ import annotations

import argparse
import contextlib
import json
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path

# Must be identical to the string used in training (train_qlora_t4.py),
# otherwise the adapter sees a prompt it was never fitted on.
SYSTEM_PROMPT = "You are a precise assistant for ROS2 development questions."

RAG_TEMPLATE = (
    "Answer the question using the ROS2 documentation excerpts below. "
    "Copy package names, commands and flags exactly as they appear in the "
    "excerpts.\n\nExcerpts:\n{context}\n\nQuestion: {question}"
)

ALL_CONFIGS = ["base", "base_rag", "tuned", "tuned_rag"]


@dataclass
class PipelineConfig:
    model_name: str = "NousResearch/Meta-Llama-3-8B-Instruct"
    adapter_dir: str | None = "adapter/qlora-ros2/best"
    index_dir: str = "data/processed/index"
    chunks_path: str = "data/processed/chunks.jsonl"
    k: int = 5
    max_context_chars: int = 6000
    max_new_tokens: int = 150     # Session 9 used 150 (5/6 base answers hit it)
    compute_dtype: str = "bf16"   # "bf16" (Ampere+/Blackwell) or "fp16" (Turing)


# -- prompt construction (pure text, CPU-safe) ---------------------------------

def build_messages(question: str, context: str | None) -> list[dict]:
    """System prompt + user turn; the user turn is the bare question without context."""
    if context is None:
        user = question
    else:
        user = RAG_TEMPLATE.format(context=context, question=question)
    return [{"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user}]


_FENCE_RE = re.compile(r"```[^\n]*\n(.*?)(?:```|\Z)", re.DOTALL)
_INLINE_RE = re.compile(r"`([^`\n]+)`")


def code_spans(text: str) -> list[str]:
    """
    Code-like spans in an answer: non-empty lines of ``` blocks (a leading
    "$ " prompt is stripped) followed by `inline` spans, de-duplicated in order.

    An unterminated fence counts to the end of the text: a 150-token cap often
    cuts an answer mid-block, and those lines are still claims.
    """
    spans: list[str] = []
    for m in _FENCE_RE.finditer(text):
        for line in m.group(1).splitlines():
            line = line.strip()
            if line.startswith("$ "):
                line = line[2:].strip()
            if line:
                spans.append(line)
    # Remove fenced regions first so their backticks are not read as inline spans.
    rest = _FENCE_RE.sub("", text)
    for m in _INLINE_RE.finditer(rest):
        s = m.group(1).strip()
        if s:
            spans.append(s)
    seen: set[str] = set()
    out = []
    for s in spans:
        if s not in seen:
            seen.add(s)
            out.append(s)
    return out


def groundedness(answer: str, context: str
                 ) -> tuple[int, int, list[tuple[str, bool]]]:
    """(n_in_context, n_spans, [(span, in_context)]) — verbatim substring match."""
    flags = [(s, s in context) for s in code_spans(answer)]
    return sum(ok for _, ok in flags), len(flags), flags


# -- model loading and generation (GPU) ----------------------------------------

def _torch_dtype(name: str):
    import torch
    if name not in ("bf16", "fp16"):
        raise ValueError(f"compute_dtype must be 'bf16' or 'fp16', got {name!r}")
    return torch.bfloat16 if name == "bf16" else torch.float16


def load_model(cfg: PipelineConfig):
    """4-bit NF4 base (same quantisation as training) + optional LoRA adapter."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=_torch_dtype(cfg.compute_dtype),
    )
    tok = AutoTokenizer.from_pretrained(cfg.model_name)
    model = AutoModelForCausalLM.from_pretrained(
        cfg.model_name,
        quantization_config=bnb,
        device_map={"": 0},               # single GPU
        attn_implementation="sdpa",
    )
    if cfg.adapter_dir:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, cfg.adapter_dir)
    model.eval()
    if torch.cuda.is_available():
        print(f"[LOAD] allocated={torch.cuda.memory_allocated() / 1e9:.2f} GB")
    return model, tok


def generate(model, tok, messages: list[dict], max_new_tokens: int = 150) -> dict:
    """Greedy generation; returns answer text, token counts, wall time, new ids."""
    import torch

    # transformers 5.x returns a BatchEncoding; return_dict=True makes 4.x agree.
    enc = tok.apply_chat_template(messages, add_generation_prompt=True,
                                  return_dict=True, return_tensors="pt")
    input_ids = enc["input_ids"].to(model.device)
    attention_mask = enc["attention_mask"].to(model.device)
    prompt_tokens = input_ids.shape[1]

    # NousResearch's tokenizer already maps eos to <|eot_id|>; dedupe keeps the list tidy.
    eos = list(dict.fromkeys([tok.eos_token_id,
                              tok.convert_tokens_to_ids("<|eot_id|>")]))
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.inference_mode():
        out = model.generate(
            input_ids=input_ids, attention_mask=attention_mask,
            max_new_tokens=max_new_tokens, do_sample=False,
            eos_token_id=eos, pad_token_id=tok.eos_token_id)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    seconds = time.perf_counter() - t0

    new_ids = out[0, prompt_tokens:].tolist()
    return {
        "answer": tok.decode(new_ids, skip_special_tokens=True),
        "prompt_tokens": prompt_tokens,
        "new_tokens": len(new_ids),
        "seconds": seconds,
        "new_ids": new_ids,
    }


# -- comparison driver ----------------------------------------------------------

def _first_divergence(tok, ref_text: str, new_ids: list[int]) -> int:
    """Index of the first token where the reference text and the new output differ."""
    ref_ids = tok(ref_text.strip(), add_special_tokens=False)["input_ids"]
    new = tok(tok.decode(new_ids, skip_special_tokens=True).strip(),
              add_special_tokens=False)["input_ids"]
    for i, (a, b) in enumerate(zip(ref_ids, new)):
        if a != b:
            return i
    return min(len(ref_ids), len(new))


def _env_info(cfg: PipelineConfig) -> dict:
    import torch
    info = {**asdict(cfg), "torch": torch.__version__}
    if torch.cuda.is_available():
        info["gpu"] = torch.cuda.get_device_name(0)
    for name in ("transformers", "peft", "bitsandbytes"):
        try:
            mod = __import__(name)
            info[name] = mod.__version__
        except Exception:                        # noqa: BLE001 - report, don't crash
            info[name] = "unavailable"
    return info


def run_compare(cfg: PipelineConfig, questions: list[str], configs: list[str],
                reference: dict | None = None, out_path: str | None = None
                ) -> dict:
    """
    Run each question through each requested config; print a grep-able report.

    NOTE: the tok/s printed here is NOT a benchmark (4-bit bnb, batch 1, no
    warmup). Phase 4 (src/eval/benchmark.py) measures speed properly.
    """
    import torch
    try:
        from rag.retriever import Retriever          # run as a script
    except ImportError:
        from src.rag.retriever import Retriever      # imported as a package

    bad = [c for c in configs if c not in ALL_CONFIGS]
    if bad:
        raise ValueError(f"unknown configs {bad}; choose from {ALL_CONFIGS}")
    if any(c.startswith("tuned") for c in configs) and not cfg.adapter_dir:
        raise ValueError("tuned configs need an adapter (--adapter)")

    retriever = None
    if any(c.endswith("_rag") for c in configs):
        retriever = Retriever(cfg.index_dir, chunks_path=cfg.chunks_path)
        print(f"[INDEX] {retriever.embeddings.shape[0]:,} chunks, "
              f"device {retriever.device}")

    model, tok = load_model(cfg)
    reference = reference or {}
    n = len(questions)
    results = {"config": _env_info(cfg), "configs": configs, "questions": []}
    stats = {c: {"new_tokens": [], "tok_s": [], "g_in": 0, "g_all": 0,
                 "repro": 0, "repro_n": 0} for c in configs}

    for qi, q in enumerate(questions, start=1):
        print(f"\n[Q {qi}/{n}] {q}")
        entry: dict = {"question": q}

        context, hits_json = None, []
        if retriever is not None:
            context, used_hits = retriever.build_context(
                q, cfg.k, cfg.max_context_chars)
            used_ids = {h.chunk_id for h in used_hits}
            for h in retriever.search(q, cfg.k):
                used = h.chunk_id in used_ids
                print(f"[RETRIEVAL] {h.rank} {h.score:.3f} {h.chunk_id}"
                      f"{'' if used else '  (dropped: max_chars)'}")
                hits_json.append({"rank": h.rank, "score": round(h.score, 4),
                                  "chunk_id": h.chunk_id, "url": h.url,
                                  "used": used})
            ctx_tokens = len(tok(context, add_special_tokens=False)["input_ids"])
            print(f"[CONTEXT] chars={len(context)} llama_tokens={ctx_tokens}")
            entry.update(retrieval=hits_json, context_chars=len(context),
                         context_llama_tokens=ctx_tokens)

        entry["runs"] = {}
        for name in configs:
            use_ctx = name.endswith("_rag")
            msgs = build_messages(q, context if use_ctx else None)
            adapter_off = (model.disable_adapter() if name.startswith("base")
                           and hasattr(model, "disable_adapter")
                           else contextlib.nullcontext())
            with adapter_off:
                g = generate(model, tok, msgs, cfg.max_new_tokens)

            run = {k: g[k] for k in ("answer", "prompt_tokens", "new_tokens",
                                     "seconds")}
            tok_s = g["new_tokens"] / g["seconds"] if g["seconds"] > 0 else 0.0
            st = stats[name]
            st["new_tokens"].append(g["new_tokens"])
            st["tok_s"].append(tok_s)

            gtxt = ""
            if use_ctx:
                a, b, flags = groundedness(g["answer"], context)
                run["grounded"] = {"in_context": a, "spans": b,
                                   "detail": [{"span": s, "in_context": ok}
                                              for s, ok in flags]}
                st["g_in"] += a
                st["g_all"] += b
                gtxt = f" | grounded spans {a}/{b}"
            print(f"[{name}] prompt_tokens={g['prompt_tokens']} "
                  f"new_tokens={g['new_tokens']} sec={g['seconds']:.1f} "
                  f"tok/s={tok_s:.1f}{gtxt}")
            print("    " + g["answer"].strip().replace("\n", "\n    "))

            ref_key = "base" if name == "base" else "tuned"
            if not use_ctx and q in reference and ref_key in reference[q]:
                ref_text = reference[q][ref_key]
                same = g["answer"].strip() == ref_text.strip()
                run["repro_session9"] = same
                st["repro_n"] += 1
                st["repro"] += int(same)
                print(f"[REPRO] identical to Session 9: {same}")
                if not same:
                    div = _first_divergence(tok, ref_text, g["new_ids"])
                    run["first_divergence_token"] = div
                    print(f"[REPRO] first divergence at token index {div}")
            entry["runs"][name] = run
        results["questions"].append(entry)

    peak = (torch.cuda.max_memory_allocated() / 1e9
            if torch.cuda.is_available() else 0.0)
    results["peak_memory_gb"] = round(peak, 2)
    results["summary"] = {}

    print("\n[SUMMARY]")
    print(f"{'config':<10} {'mean_new_tok':>12} {'mean_tok/s':>10} "
          f"{'grounded':>9} {'repro':>7}")
    for name in configs:
        st = stats[name]
        mean_tok = sum(st["new_tokens"]) / len(st["new_tokens"])
        mean_ts = sum(st["tok_s"]) / len(st["tok_s"])
        g = f"{st['g_in']}/{st['g_all']}" if name.endswith("_rag") else "-"
        r = f"{st['repro']}/{st['repro_n']}" if st["repro_n"] else "-"
        print(f"{name:<10} {mean_tok:>12.1f} {mean_ts:>10.1f} {g:>9} {r:>7}")
        results["summary"][name] = {
            "mean_new_tokens": mean_tok, "mean_tok_s": mean_ts,
            "grounded_in_context": st["g_in"], "grounded_spans": st["g_all"],
            "repro_matches": st["repro"], "repro_total": st["repro_n"]}
    print(f"[SUMMARY] peak torch.cuda.max_memory_allocated = {peak:.2f} GB")

    if out_path:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        Path(out_path).write_text(
            json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[SAVE] {out_path}")
    return results


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--compare", action="store_true",
                    help="run the ablation over --questions-json")
    ap.add_argument("--question", help="a single ad-hoc question")
    ap.add_argument("--questions-json",
                    default="benchmarks/ablation_base_vs_tuned.json",
                    help="questions are the keys of this file, in order; the "
                         "values are the Session 9 answers used for [REPRO]")
    ap.add_argument("--configs", default=",".join(ALL_CONFIGS),
                    help="comma list from: " + ",".join(ALL_CONFIGS))
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--max-new-tokens", type=int, default=150)
    ap.add_argument("--compute-dtype", choices=["bf16", "fp16"], default="bf16")
    ap.add_argument("--model", default=PipelineConfig.model_name)
    ap.add_argument("--adapter", default=PipelineConfig.adapter_dir)
    ap.add_argument("--index", default=PipelineConfig.index_dir)
    ap.add_argument("--chunks", default=PipelineConfig.chunks_path)
    ap.add_argument("--out", default="benchmarks/ablation_rag.json")
    ap.add_argument("--no-save", action="store_true")
    args = ap.parse_args()

    if not args.compare and not args.question:
        ap.error("give --compare or --question")

    cfg = PipelineConfig(
        model_name=args.model, adapter_dir=args.adapter or None,
        index_dir=args.index, chunks_path=args.chunks, k=args.k,
        max_new_tokens=args.max_new_tokens, compute_dtype=args.compute_dtype)
    configs = [c.strip() for c in args.configs.split(",") if c.strip()]

    reference = None
    if args.question:
        questions, out = [args.question], None
    else:
        reference = json.loads(
            Path(args.questions_json).read_text(encoding="utf-8"))
        questions = list(reference)
        if args.limit:
            questions = questions[:args.limit]
        out = None if args.no_save else args.out

    run_compare(cfg, questions, configs, reference=reference, out_path=out)


if __name__ == "__main__":
    # Make `from rag.retriever import ...` work when run as a script.
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    main()
