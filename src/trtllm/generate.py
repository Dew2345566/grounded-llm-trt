"""
Run the FP8 TensorRT-LLM checkpoint on the six eval questions and compare every answer with
the HF NF4 answers stored in benchmarks/ablation_rag.json.

Why this exists: the project's claim is "fine-tuning teaches form, retrieval supplies facts"
(base Llama-3 invents `sudo apt install colcon`; retrieval puts the exact
`python3-colcon-common-extensions` in the prompt and the tuned model copies it). Before any
speed number from TensorRT-LLM means something, the FP8 model must still *copy that string*.
This script answers one question: does the quantised, compiled model keep the exact grounded
strings?

Why the prompts are rebuilt from stored chunk_ids and not re-retrieved: an ablation changes
one variable. Here the variable is the runtime plus the quantisation (HF + NF4 -> TRT-LLM +
FP8). Re-running the retriever would add a second variable (the embedding model runs on a
different device, ties and float noise can reorder hits) and would need sentence-transformers
inside the container. benchmarks/ablation_rag.json stores, per question, which chunk_ids were
used and in which rank order, so the context is rebuilt with the same format string as
Retriever.build_context. Proof, not trust: every rebuilt context is compared with the stored
context_chars, and every tokenised prompt with the stored prompt_tokens. If any of those
differ, nothing is generated.

Why the comparison target is the HF NF4 answers: they are the existing, reviewed answers for
the same weights (merged adapter == NF4 base + LoRA up to the merge error measured in
verify_merge). The "base" configs are not run: the merged checkpoint has the adapter baked
in, so there is no base model to switch to.

Why exact-match identity is expected to be partial: NF4 and FP8 round the weights
differently, and the kernels differ (bitsandbytes dequantise-then-matmul against FP8 tensor
cores with fp8 activation scales). Greedy decoding turns any logit nudge at a near-tie into a
different token, and every later token follows from it; LIMITATIONS already records that
greedy output is not reproducible across GPUs even on the same quantisation (T4 vs 5070 Ti:
5/6 tuned, 0/6 base). So identical_to_hf is reported, together with the index of the first
diverging token, but it is not a pass/fail criterion. The key metric is whether the exact
grounded strings survive (the KEY line, the grounded-span counts).

Prompt handling: the chat template is applied exactly once here, with the same arguments as
src/rag/pipeline.generate, and the token ids are handed to TensorRT-LLM as
{"prompt_token_ids": ids}. In 1.4.0rc4 that path skips the input processor, so no second
<|begin_of_text|> can be added. A CHECK compares the ids echoed back by the engine with ours.

Memory: TensorRT-LLM runs the model in a worker process, so torch.cuda.max_memory_allocated()
in this process reads 0. GPU memory is read from nvidia-smi before and after the load (it
includes whatever the desktop already holds). Timings below are spike timing, not a benchmark:
batch 1, one warm-up-free pass, six prompts per config.

Run (inside the TRT-LLM container, see scripts/trtllm.sh):
    bash scripts/trtllm.sh python3 src/trtllm/generate.py
    bash scripts/trtllm.sh python3 src/trtllm/generate.py --configs tuned_rag --no-save
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

# Make `from src...` work when run as `python3 src/trtllm/generate.py` (sys.path[0] is then
# src/trtllm, not the repo root).
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.rag.pipeline import (
    _first_divergence,
    build_messages,
    groundedness,
)

DEFAULT_MODEL = "/llm/quant/llama3-8b-ros2-fp8"
DEFAULT_ABLATION = "benchmarks/ablation_rag.json"
DEFAULT_CHUNKS = "data/processed/chunks.jsonl"
DEFAULT_META = "data/processed/index/meta.jsonl"
DEFAULT_OUT = "benchmarks/trtllm_fp8_answers.json"
EOT_TOKEN = "<|eot_id|>"
EOT_ID = 128009
RUNNABLE_CONFIGS = ("tuned", "tuned_rag")  # the merged model has the adapter baked in
CONTEXT_SEPARATOR = "\n\n---\n\n"          # must match Retriever.build_context
TIMING_LABEL = "spike timing, not a benchmark"


@dataclass
class GenerateConfig:
    model: str = DEFAULT_MODEL
    ablation: str = DEFAULT_ABLATION
    chunks: str = DEFAULT_CHUNKS
    meta: str = DEFAULT_META
    configs: list[str] = field(default_factory=lambda: list(RUNNABLE_CONFIGS))
    max_new_tokens: int | None = None   # None: take it from the ablation file's config
    # Fraction of the GPU memory that is *free after the weights are loaded* given to the KV
    # cache (TRT-LLM's default is 0.9). FP8 weights take ~8.5 GB of a 16 GB card, the desktop
    # holds ~2.4 GB, so ~5 GB is free; 0.9 of that leaves too little for CUDA graphs and
    # activations. One request needs at most 2048 tokens x 128 KiB/token (32 layers x 8 KV
    # heads x 128 dim x K and V x 2 bytes) = 0.25 GiB, so 0.3 (~1.5 GiB) is ample.
    kv_mem_fraction: float = 0.3
    # Longest prompt is 1,212 tokens and answers are capped at 150: 2048 covers it with room.
    max_seq_len: int = 2048
    # Batch 1 like the HF run: batched kernels can round differently, which would add a
    # second variable to the comparison.
    max_batch_size: int = 1
    out: str = DEFAULT_OUT
    save: bool = True


# --------------------------------------------------------------------------------------
# Pure helpers (no torch, no tensorrt_llm: unit-tested on the host)
# --------------------------------------------------------------------------------------


class Checker:
    """Prints grep-able `CHECK name PASS|FAIL (detail)` lines and remembers them."""

    def __init__(self) -> None:
        self.results: list[dict] = []

    def check(self, name: str, ok: bool, detail: str = "") -> bool:
        print(f"CHECK {name} {'PASS' if ok else 'FAIL'}" + (f" ({detail})" if detail else ""))
        self.results.append({"name": name, "ok": bool(ok), "detail": detail})
        return bool(ok)

    @property
    def all_ok(self) -> bool:
        return all(r["ok"] for r in self.results)


def load_jsonl_field(path: str | Path, key: str, value: str) -> dict[str, str]:
    """{row["chunk_id"]: row[value]} for a JSONL file (chunks.jsonl, meta.jsonl)."""
    out: dict[str, str] = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                row = json.loads(line)
                out[row[key]] = row[value]
    return out


def rebuild_context(retrieval: list[dict], texts: dict[str, str],
                    breadcrumbs: dict[str, str]) -> str:
    """
    Reproduce Retriever.build_context from the hits stored in the ablation file.

    build_context formats each hit as "[rank] breadcrumb\\ntext", stops adding hits once the
    character budget would be exceeded, and joins what it kept with "\\n\\n---\\n\\n". The
    ablation file stores `used` per hit, so the budget decision is replayed, not recomputed:
    keep the hits with used=True in rank order. A missing chunk_id raises KeyError (the
    chunk file does not match the one the ablation ran on).
    """
    used = sorted((h for h in retrieval if h.get("used")), key=lambda h: h["rank"])
    blocks = [f"[{h['rank']}] {breadcrumbs[h['chunk_id']]}\n{texts[h['chunk_id']]}"
              for h in used]
    return CONTEXT_SEPARATOR.join(blocks)


def stop_ids(eos_token_id: int | None, eot_id: int) -> list[int]:
    """Deduplicated stop set, same as pipeline.generate: [tok.eos_token_id, <|eot_id|>]."""
    ids = [i for i in (eos_token_id, eot_id) if i is not None]
    return list(dict.fromkeys(ids))


def hf_comparable_new_tokens(token_ids: list[int], finish_reason: str | None,
                             stop_set: list[int]) -> int:
    """
    New-token count the way HF generate counts it: the stop token is included.

    TensorRT-LLM may or may not return the end token in token_ids. If the request finished
    on a stop and the last id is not a stop id, the stop token was swallowed, so add one.
    """
    n = len(token_ids)
    if finish_reason == "stop" and (not token_ids or token_ids[-1] not in stop_set):
        n += 1
    return n


def find_key_question(questions: list[str], needle: str = "colcon") -> tuple[int, int]:
    """(index of the first question containing needle, number of matches); (-1, 0) if none."""
    hits = [i for i, q in enumerate(questions) if needle.lower() in q.lower()]
    return (hits[0], len(hits)) if hits else (-1, 0)


def grounded_counts(grounded: dict | None) -> tuple[int, int] | None:
    """(in_context, spans) from a pipeline `grounded` entry; None when there was no context."""
    if not grounded:
        return None
    return int(grounded["in_context"]), int(grounded["spans"])


def summarize(rows: list[dict], configs: list[str]) -> dict:
    """
    Per-config summary of comparison rows.

    Each row: {"config", "identical", "new_tokens", "hf_new_tokens", "grounded", "hf_grounded"}
    where the grounded entries are pipeline-style dicts or None. Grounded sums are None for
    configs without context.
    """
    out: dict = {}
    for cfg in configs:
        sel = [r for r in rows if r["config"] == cfg]
        if not sel:
            continue
        n = len(sel)
        entry = {
            "n": n,
            "identical": sum(1 for r in sel if r["identical"]),
            "mean_new_tokens_trt": sum(r["new_tokens"] for r in sel) / n,
            "mean_new_tokens_hf": sum(r["hf_new_tokens"] for r in sel) / n,
            "grounded_trt": None,
            "grounded_hf": None,
        }
        for key, src in (("grounded_trt", "grounded"), ("grounded_hf", "hf_grounded")):
            counts = [grounded_counts(r.get(src)) for r in sel]
            if all(c is not None for c in counts):
                entry[key] = {"in_context": sum(c[0] for c in counts),
                              "spans": sum(c[1] for c in counts)}
        out[cfg] = entry
    return out


def fmt_grounded(g: dict | None) -> str:
    return "-" if g is None else f"{g['in_context']}/{g['spans']}"


def one_line(text: str, limit: int = 160) -> str:
    """First `limit` characters with newlines shown as \\n, so each answer is one log line."""
    return text[:limit].replace("\r", "").replace("\n", "\\n")


# --------------------------------------------------------------------------------------
# GPU / environment probes
# --------------------------------------------------------------------------------------


def nvidia_smi(query: str) -> str | None:
    """One value from nvidia-smi --query-gpu (first GPU), or None if unavailable."""
    try:
        res = subprocess.run(
            ["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=30, check=True)
    except (OSError, subprocess.SubprocessError):
        return None
    lines = res.stdout.strip().splitlines()
    return lines[0].strip() if lines else None


def gpu_mem_used_mib() -> int | None:
    v = nvidia_smi("memory.used")
    try:
        return int(float(v)) if v is not None else None
    except ValueError:
        return None


def read_quant_block(model_dir: str | Path) -> dict | None:
    """The "quantization" block of hf_quant_config.json (whole file if no such key)."""
    p = Path(model_dir) / "hf_quant_config.json"
    if not p.exists():
        return None
    data = json.loads(p.read_text(encoding="utf-8"))
    return data.get("quantization", data)


# --------------------------------------------------------------------------------------
# Prompt construction and the pre-flight checks
# --------------------------------------------------------------------------------------


def tokenize_prompt(tok, messages: list[dict]) -> list[int]:
    """Chat template applied once, same arguments as pipeline.generate; returns token ids."""
    enc = tok.apply_chat_template(messages, add_generation_prompt=True,
                                  return_dict=True, return_tensors="pt")
    return enc["input_ids"][0].tolist()


def build_prompts(cfg: GenerateConfig, ablation: dict, tok, chk: Checker) -> list[dict]:
    """
    One entry per (question, config): {"q", "config", "ids", "context"}.

    Runs the context_chars and prompt_tokens checks; the caller must not generate if
    chk.all_ok is False.
    """
    needs_ctx = any(c.endswith("_rag") for c in cfg.configs)
    texts: dict[str, str] = {}
    crumbs: dict[str, str] = {}
    if needs_ctx:
        texts = load_jsonl_field(cfg.chunks, "chunk_id", "text")
        crumbs = load_jsonl_field(cfg.meta, "chunk_id", "breadcrumb")
        print(f"loaded {len(texts):,} chunk texts, {len(crumbs):,} breadcrumbs")

    prompts: list[dict] = []
    for qi, entry in enumerate(ablation["questions"], start=1):
        question = entry["question"]
        context = None
        if needs_ctx:
            context = rebuild_context(entry["retrieval"], texts, crumbs)
            chk.check(f"context_chars q{qi}", len(context) == entry["context_chars"],
                      f"rebuilt={len(context)} stored={entry['context_chars']}")
        for name in cfg.configs:
            use_ctx = name.endswith("_rag")
            msgs = build_messages(question, context if use_ctx else None)
            ids = tokenize_prompt(tok, msgs)
            hf_tokens = entry["runs"][name]["prompt_tokens"]
            chk.check(f"prompt_tokens q{qi} {name}", len(ids) == hf_tokens,
                      f"trt={len(ids)} hf={hf_tokens}")
            prompts.append({"q": qi, "config": name, "ids": ids,
                            "context": context if use_ctx else None})

    bos = tok.bos_token_id
    bad_bos = [p for p in prompts if p["ids"][:1] != [bos] or p["ids"].count(bos) != 1]
    chk.check("single_bos all prompts", not bad_bos,
              f"prompts with a missing or doubled bos={len(bad_bos)}")
    longest = max(len(p["ids"]) for p in prompts)
    need = longest + (cfg.max_new_tokens or 0)
    chk.check("fits max_seq_len", need <= cfg.max_seq_len,
              f"longest prompt {longest} + max_new_tokens {cfg.max_new_tokens} = {need} "
              f"vs max_seq_len {cfg.max_seq_len}")
    return prompts


# --------------------------------------------------------------------------------------
# Generation (heavy imports inside)
# --------------------------------------------------------------------------------------


def run(cfg: GenerateConfig) -> bool:
    from transformers import AutoTokenizer

    print(f"config      {cfg}")
    bad = [c for c in cfg.configs if c not in RUNNABLE_CONFIGS]
    if bad:
        print(f"ERROR: unknown or unrunnable configs {bad}; choose from {list(RUNNABLE_CONFIGS)}")
        return False
    ablation = json.loads(Path(cfg.ablation).read_text(encoding="utf-8"))
    if cfg.max_new_tokens is None:
        cfg.max_new_tokens = int(ablation["config"]["max_new_tokens"])
    questions = [e["question"] for e in ablation["questions"]]
    print(f"ablation    {cfg.ablation}: {len(questions)} questions, "
          f"max_new_tokens={cfg.max_new_tokens}")

    tok = AutoTokenizer.from_pretrained(cfg.model)
    eot_id = tok.convert_tokens_to_ids(EOT_TOKEN)
    chk = Checker()
    chk.check("eot id", eot_id == EOT_ID, f"{EOT_TOKEN} -> {eot_id}")
    prompts = build_prompts(cfg, ablation, tok, chk)
    if not chk.all_ok:
        print("ABORT: pre-flight checks failed, nothing generated")
        return False

    import tensorrt_llm
    from tensorrt_llm import LLM, KvCacheConfig, SamplingParams

    stop_set = stop_ids(tok.eos_token_id, eot_id)
    # Greedy twice over: temperature 0 and top_k 1 both mean argmax in 1.4.0rc4. Setting
    # them explicitly also protects against generation_config.json (temperature 0.6,
    # top_p 0.9) leaking in if the library default for it ever changes. end_id is explicit
    # so the library does not derive its own stop ids; the rest of the HF stop set (if any)
    # goes to stop_token_ids.
    sampling = SamplingParams(
        max_tokens=cfg.max_new_tokens, temperature=0.0, top_k=1, end_id=eot_id, pad_id=eot_id,
        stop_token_ids=[i for i in stop_set if i != eot_id] or None)
    # Block reuse off: later prompts share the system prompt, and re-using cached KV blocks
    # (computed in a different chunk shape) would add a numerical variable to a comparison
    # that is about one variable.
    kv = KvCacheConfig(free_gpu_memory_fraction=cfg.kv_mem_fraction, enable_block_reuse=False)

    mem_before = gpu_mem_used_mib()
    t0 = time.perf_counter()
    llm = LLM(model=cfg.model, kv_cache_config=kv, max_seq_len=cfg.max_seq_len,
              max_batch_size=cfg.max_batch_size, max_num_tokens=cfg.max_seq_len)
    load_s = time.perf_counter() - t0
    mem_after = gpu_mem_used_mib()
    print(f"load        {load_s:.1f}s ({TIMING_LABEL}); nvidia-smi memory.used "
          f"before={mem_before} MiB after={mem_after} MiB")

    results = {q: {"question": questions[q - 1], "index": q, "runs": {}}
               for q in range(1, len(questions) + 1)}
    rows: list[dict] = []
    gen_s = 0.0
    try:
        for p in prompts:
            qi, name = p["q"], p["config"]
            t0 = time.perf_counter()
            out = llm.generate({"prompt_token_ids": p["ids"]}, sampling, use_tqdm=False)
            gen_s += time.perf_counter() - t0
            if isinstance(out, list):
                out = out[0]
            comp = out.outputs[0]
            new_ids = list(comp.token_ids)
            finish = str(comp.finish_reason) if comp.finish_reason is not None else None
            answer = tok.decode(new_ids, skip_special_tokens=True)
            n_new = hf_comparable_new_tokens(new_ids, finish, stop_set)

            echoed = getattr(out, "prompt_token_ids", None)
            if echoed is None:
                print(f"CHECK engine_prompt_ids q{qi} {name} SKIP (RequestOutput has no "
                      f"prompt_token_ids)")
            else:
                chk.check(f"engine_prompt_ids q{qi} {name}", list(echoed) == p["ids"],
                          f"engine={len(echoed)} ours={len(p['ids'])}")

            hf_run = ablation["questions"][qi - 1]["runs"][name]
            identical = answer == hf_run["answer"]
            div = None if identical else _first_divergence(tok, hf_run["answer"], new_ids)
            grounded = None
            if p["context"] is not None:
                a, b, flags = groundedness(answer, p["context"])
                grounded = {"in_context": a, "spans": b,
                            "detail": [{"span": s, "in_context": ok} for s, ok in flags]}

            results[qi]["runs"][name] = {
                "answer": answer, "new_tokens": n_new, "raw_token_ids": len(new_ids),
                "finish_reason": finish, "prompt_tokens": len(p["ids"]),
                "grounded": grounded, "identical_to_hf": identical,
                "first_divergence_token": div, "hf_new_tokens": hf_run["new_tokens"]}
            rows.append({"config": name, "identical": identical, "new_tokens": n_new,
                         "hf_new_tokens": hf_run["new_tokens"], "grounded": grounded,
                         "hf_grounded": hf_run.get("grounded")})
            print(f"ANSWER q{qi} {name} new_tokens={n_new} hf_new_tokens={hf_run['new_tokens']} "
                  f"identical={'yes' if identical else 'no'} "
                  f"first_divergence={div if div is not None else '-'} "
                  f"grounded={fmt_grounded(grounded)} finish={finish}")
            print("    " + one_line(answer))

        trt_version = tensorrt_llm.__version__
    finally:
        llm.shutdown()

    summary = summarize(rows, cfg.configs)
    for name in cfg.configs:
        s = summary[name]
        print(f"SUMMARY {name} identical {s['identical']}/{s['n']} "
              f"mean_new_tokens trt={s['mean_new_tokens_trt']:.1f} "
              f"hf={s['mean_new_tokens_hf']:.1f} "
              f"grounded_spans trt={fmt_grounded(s['grounded_trt'])} "
              f"hf={fmt_grounded(s['grounded_hf'])}")

    key = {"needle": "colcon", "config": "tuned_rag", "string": "python3-colcon-common-extensions",
           "question_index": None, "question": None, "n_matches": 0, "contains": None}
    if "tuned_rag" in cfg.configs:
        ki, n_match = find_key_question(questions, "colcon")
        if ki >= 0:
            ans = results[ki + 1]["runs"]["tuned_rag"]["answer"]
            key.update(question_index=ki + 1, question=questions[ki], n_matches=n_match,
                       contains=key["string"] in ans)
            print(f"KEY matched q{ki + 1} {questions[ki]!r} ({n_match} questions contain "
                  f"'colcon'; using the first)")
            print(f"KEY colcon tuned_rag contains '{key['string']}': {key['contains']}")
        else:
            print("KEY no question contains 'colcon'")
    else:
        print("KEY skipped (tuned_rag not in --configs)")

    print(f"TIMING      load={load_s:.1f}s generation={gen_s:.1f}s for {len(prompts)} answers "
          f"({TIMING_LABEL})")
    print(f"GPU MEMORY  nvidia-smi memory.used after load={mem_after} MiB "
          f"(includes the desktop; before load={mem_before} MiB)")

    if cfg.save:
        env_keys = ("TRTLLM_IMAGE", "NVIDIA_PYTORCH_VERSION", "NVIDIA_BUILD_ID")
        payload = {
            "environment": {
                "tensorrt_llm": trt_version,
                "image_env": {k: os.environ[k] for k in env_keys if k in os.environ} or None,
                "gpu": nvidia_smi("name"),
                "quantization": read_quant_block(cfg.model),
                "kv_cache_free_gpu_memory_fraction": cfg.kv_mem_fraction,
                "kv_cache_enable_block_reuse": False,
                "max_seq_len": cfg.max_seq_len,
                "max_batch_size": cfg.max_batch_size,
                "sampling": {"temperature": 0.0, "top_k": 1, "end_id": eot_id,
                             "stop_token_ids": sampling.stop_token_ids},
            },
            "config": asdict(cfg),
            "timing": {"label": TIMING_LABEL, "load_s": round(load_s, 2),
                       "generation_s": round(gen_s, 2),
                       "gpu_memory_used_mib_before_load": mem_before,
                       "gpu_memory_used_mib_after_load": mem_after},
            "checks": chk.results,
            "questions": [results[q] for q in sorted(results)],
            "summary": summary,
            "key": key,
        }
        out_path = Path(cfg.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"SAVE        {cfg.out}")
    return chk.all_ok


def main(argv: list[str] | None = None) -> int:
    d = GenerateConfig()
    ap = argparse.ArgumentParser(
        description="FP8 TensorRT-LLM answers vs the HF NF4 answers, same prompts, greedy.")
    ap.add_argument("--model", default=d.model, help="ModelOpt FP8 HF checkpoint directory")
    ap.add_argument("--ablation", default=d.ablation, help="ablation JSON with the stored runs")
    ap.add_argument("--chunks", default=d.chunks, help="chunks.jsonl (chunk_id, text)")
    ap.add_argument("--meta", default=d.meta, help="index meta.jsonl (chunk_id, breadcrumb)")
    ap.add_argument("--configs", default=",".join(d.configs),
                    help="comma list from: " + ",".join(RUNNABLE_CONFIGS))
    ap.add_argument("--max-new-tokens", type=int, default=None,
                    help="default: the value in the ablation file's config (150)")
    ap.add_argument("--kv-mem-fraction", type=float, default=d.kv_mem_fraction,
                    help="fraction of GPU memory free after the weights load given to the KV "
                         "cache (library default 0.9; 0.3 is ample for 2048-token requests)")
    ap.add_argument("--max-seq-len", type=int, default=d.max_seq_len)
    ap.add_argument("--max-batch-size", type=int, default=d.max_batch_size)
    ap.add_argument("--out", default=d.out)
    ap.add_argument("--no-save", action="store_true")
    args = ap.parse_args(argv)
    cfg = GenerateConfig(
        model=args.model, ablation=args.ablation, chunks=args.chunks, meta=args.meta,
        configs=[c.strip() for c in args.configs.split(",") if c.strip()],
        max_new_tokens=args.max_new_tokens, kv_mem_fraction=args.kv_mem_fraction,
        max_seq_len=args.max_seq_len, max_batch_size=args.max_batch_size, out=args.out,
        save=not args.no_save)
    return 0 if run(cfg) else 1


if __name__ == "__main__":
    sys.exit(main())
