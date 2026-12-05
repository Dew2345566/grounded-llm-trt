"""
Phase 4 benchmark: latency, throughput and GPU memory of HF Transformers NF4 vs TensorRT-LLM
FP8, on identical token-id prompts.

Why this exists: src/trtllm/generate.py proved the FP8 model still copies the grounded
strings; this file answers the other half of the Phase 4 question, "is the compiled runtime
actually faster, and what does it cost in memory?". Every number has to survive an
interviewer asking "compared with what, on which prompts, measured how?", so the design
removes every variable except the one under test.

One variable, stated honestly: the HF side runs the merged bf16 checkpoint quantised to NF4
by bitsandbytes, the TRT side runs the same merged checkpoint quantised to FP8 by ModelOpt.
bf16 (16 GB) does not fit the 16 GB card, so the runtime and the weight format change
together; they cannot be separated on this hardware. LIMITATIONS must say so, and the report
repeats it under the table. (--adapter runs a separate HF configuration, hf_nf4_peft: base
NF4 + the LoRA adapter through PEFT, which shows what the un-merged adapter costs on its own.
It writes its own JSON, bench_hf_nf4_peft.json, and is not part of the markdown report, which
compares hf_nf4 with trtllm_fp8 only.)

Identical inputs: both backends build the prompts with generate.build_prompts, which rebuilds
every context from the stored chunk ids and aborts unless context_chars, prompt_tokens and
the single-BOS check all pass. The token ids are what both runtimes receive, and a SHA-256
of all of them is stored in each JSON; --report refuses to compare two files whose hashes
differ.

Two scenarios: "rag" (the six tuned_rag prompts, about 1.1k tokens, prefill-heavy) and
"short" (the six tuned prompts, a system prompt plus one question, decode-heavy). A batch of
size b is the scenario's six prompts cycled to length b, so both backends see the same batch.
TRT-LLM runs with KV block reuse off so a duplicated prompt in the batch gets no free prefix
hit that HF does not get.

Method, identical on both backends, per (scenario, b): one untimed warm-up of the full run,
then --reps timed pairs of (a) a run that produces exactly 1 new token, (b) a run that
produces exactly N new tokens. Medians are reported.
    TTFT              = median T_1                      (prefill + first token, whole batch)
    decode tok/s      = b * (N - 1) / (T_N - T_1)       (aggregate over the batch)
    per-sequence      = decode tok/s / b
    e2e               = median T_N
    total tok/s       = b * N / T_N                     (prefill included)
Subtracting T_1 removes the prefill and the first token from the decode rate without
needing per-token timestamps, which HF generate() does not expose and which streaming would
distort. The output length is forced (HF min_new_tokens == max_new_tokens, TRT ignore_eos)
so every request in every rep generates exactly N tokens; a CHECK per run counts them. A
benchmark where the model stops early on one backend measures nothing.

HF pads the batch on the left to the longest prompt (extra prefill FLOPs that TRT-LLM's
packed in-flight batching does not spend); that is part of what "using the stock runtime"
costs and is the reason batching helps TRT-LLM more. Time is wall clock around the call,
with torch.cuda.synchronize() on the HF side; the TRT call returns only after the last
token, so no sync is needed there.

Memory: torch.cuda.max_memory_allocated reads 0 under TRT-LLM (the model lives in a worker
process), so both backends are measured the same way with nvidia-smi: a poller samples
memory.used about every 100 ms and the peak inside each (scenario, b) window is recorded,
together with the idle reading before the load and the reading after it. This includes the
~0.6-2.4 GB the desktop holds, equally on both sides. TRT-LLM preallocates its KV pool
(--kv-mem-fraction of what is free after the weights), so its peak is a reservation, not
the need; the report says this too. HF additionally records torch's own peak allocation and
peak reserved memory per cell. Before each HF cell the cache is emptied and `cell_start_mib`
(memory.used at that moment) is recorded, so a cell's peak is not inflated by blocks the
caching allocator still holds from earlier cells.

Run (HF on the host, TRT in the container, one after the other, never together):
    python src/eval/benchmark.py --backend hf
    bash scripts/trtllm.sh python3 src/eval/benchmark.py --backend trtllm
    python src/eval/benchmark.py --report
Smoke first: add `--batch-sizes 1 --new-tokens 8 --reps 1 --no-save`.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import platform
import statistics
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from itertools import pairwise
from pathlib import Path

# Make `from src...` work when run as `python3 src/eval/benchmark.py` (sys.path[0] is then
# src/eval, not the repo root).
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.trtllm.generate import (
    Checker,
    GenerateConfig,
    build_prompts,
    gpu_mem_used_mib,
    nvidia_smi,
    read_quant_block,
    stop_ids,
)

HF_MERGED = "D:/llm/merged/llama3-8b-ros2-bf16"
HF_BASE = "NousResearch/Meta-Llama-3-8B-Instruct"
DEFAULT_ADAPTER = "adapter/qlora-ros2/best"
TRT_MODEL = "/llm/quant/llama3-8b-ros2-fp8"
DEFAULT_ABLATION = "benchmarks/ablation_rag.json"
EOT_TOKEN = "<|eot_id|>"
EOT_ID = 128009

# scenario name -> the ablation config whose prompts it uses
SCENARIOS = {"rag": "tuned_rag", "short": "tuned"}
BACKENDS = {"hf_nf4": "HF Transformers NF4 (merged bf16 -> NF4)",
            "hf_nf4_peft": "HF Transformers NF4 + PEFT adapter (un-merged)",
            "trtllm_fp8": "TensorRT-LLM 1.4 FP8 (merged bf16 -> FP8)"}
DEFAULT_OUTS = {"hf_nf4": "benchmarks/bench_hf_nf4.json",
                "hf_nf4_peft": "benchmarks/bench_hf_nf4_peft.json",
                "trtllm_fp8": "benchmarks/bench_trtllm_fp8.json"}
DEFAULT_REPORT = "benchmarks/benchmark.md"


@dataclass
class BenchConfig:
    backend: str = "hf"                       # "hf" or "trtllm"
    model: str | None = None                  # None: resolved per backend
    adapter: str | None = None                # hf only: PEFT adapter dir (un-merged row)
    ablation: str = DEFAULT_ABLATION
    chunks: str = "data/processed/chunks.jsonl"
    meta: str = "data/processed/index/meta.jsonl"
    batch_sizes: list[int] = field(default_factory=lambda: [1, 4, 8])
    scenarios: list[str] = field(default_factory=lambda: ["rag", "short"])
    new_tokens: int = 128
    reps: int = 3
    # Fraction of the GPU memory that is free *after the weights load* given to the KV pool.
    # FP8 weights take ~8.5 GB of 16; 0.5 of the rest is ~2.5 GB, about 10x the 8 x 1.4k
    # tokens x 128 KiB/token = 1.4 GiB the largest batch can hold at once, and it leaves room
    # for CUDA graphs and activations. (Same reasoning as generate.py, which used 0.3 for
    # batch 1.)
    kv_mem_fraction: float = 0.5
    max_seq_len: int = 2048                   # longest prompt 1.2k + 128 new tokens fits
    # Prefill budget per scheduler iteration. A b=8 RAG batch is ~9.6k prompt tokens; with a
    # smaller limit the scheduler must split the prefill (chunked prefill) or reject it, and
    # either would change what TTFT measures. 16384 holds the whole batch in one step.
    max_num_tokens: int = 16384
    out: str | None = None                    # None: DEFAULT_OUTS[label] / DEFAULT_REPORT
    save: bool = True
    hf_json: str = DEFAULT_OUTS["hf_nf4"]     # report inputs
    trt_json: str = DEFAULT_OUTS["trtllm_fp8"]

    @property
    def label(self) -> str:
        if self.backend == "trtllm":
            return "trtllm_fp8"
        return "hf_nf4_peft" if self.adapter else "hf_nf4"

    @property
    def resolved_model(self) -> str:
        if self.model:
            return self.model
        if self.backend == "trtllm":
            return TRT_MODEL
        return HF_BASE if self.adapter else HF_MERGED


# --------------------------------------------------------------------------------------
# Pure helpers (no torch, no tensorrt_llm: unit-tested on the host)
# --------------------------------------------------------------------------------------


def cycle_batch(items: list, b: int) -> list:
    """The first b items, cycling: b=1 -> [1]; b=4 -> [1..4]; b=8 over 6 items -> 1..6,1,2."""
    if b < 1:
        raise ValueError(f"batch size must be >= 1, got {b}")
    if not items:
        raise ValueError("cannot build a batch from zero prompts")
    return [items[i % len(items)] for i in range(b)]


def median(values: list[float]) -> float:
    return float(statistics.median(values))


def derive_metrics(t1_s: list[float], tn_s: list[float], b: int, n: int) -> dict:
    """
    Medians and derived rates from raw per-rep times (seconds).

    decode_tok_s = b * (N - 1) / (T_N - T_1): after the first token every sequence emits one
    token per step, so (T_N - T_1) is the time for N - 1 decode steps over b sequences. If
    the median difference is not positive (noise swamped the decode time, e.g. N too small)
    the decode rates are None instead of a meaningless negative number.
    """
    if n < 2:
        raise ValueError("new_tokens must be >= 2 to separate prefill from decode")
    t1, tn = median(t1_s), median(tn_s)
    out = {"t1_median_s": t1, "tn_median_s": tn, "ttft_ms": t1 * 1000.0,
           "e2e_s": tn, "total_tok_s": b * n / tn if tn > 0 else None,
           "decode_tok_s": None, "per_seq_decode_tok_s": None}
    if tn > t1:
        agg = b * (n - 1) / (tn - t1)
        out["decode_tok_s"] = agg
        out["per_seq_decode_tok_s"] = agg / b
    return out


def prompt_hash(scenario_ids: dict[str, list[list[int]]]) -> str:
    """SHA-256 over every token id of every prompt, keyed by scenario (order-insensitive)."""
    blob = json.dumps({k: scenario_ids[k] for k in sorted(scenario_ids)},
                      separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def token_stats(lengths: list[int]) -> dict:
    return {"min": min(lengths), "median": median([float(x) for x in lengths]),
            "max": max(lengths)}


def parse_mem_line(line: str) -> int | None:
    """One nvidia-smi `memory.used` csv line (MiB, no units) -> int, None if not a number."""
    try:
        return int(float(line.strip().splitlines()[0]))
    except (ValueError, IndexError):
        return None


def peak_in_window(samples: list[tuple[float, int]], t0: float, t1: float) -> int | None:
    """
    Max MiB among samples with t0 <= t <= t1. If the window caught no sample (a poll slower
    than the window) fall back to the last sample taken before t1, the best available
    estimate of the level during the window; None if there is nothing at all.
    """
    inside = [m for t, m in samples if t0 <= t <= t1]
    if inside:
        return max(inside)
    before = [m for t, m in samples if t <= t1]
    return before[-1] if before else None


class MemoryPoller:
    """
    Background nvidia-smi `memory.used` sampler (about every `interval_ms`).

    Preferred path: one long-lived `nvidia-smi -lms` process whose lines a reader thread
    timestamps (no process spawn during timed runs, so the poller barely touches the CPU
    that the HF decode loop is bound by). If that produces nothing within 2 s (an nvidia-smi
    build that buffers its pipe), fall back to calling `reader()` in a loop. `reader` is
    injectable so the logic is testable without a GPU.
    """

    def __init__(self, interval_ms: int = 100, reader=gpu_mem_used_mib,
                 use_stream: bool = True) -> None:
        self.interval_ms = interval_ms
        self.reader = reader
        self.use_stream = use_stream
        self.samples: list[tuple[float, int]] = []
        self.mode = "none"
        self._stop = threading.Event()
        self._proc: subprocess.Popen | None = None
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if self.use_stream and self._start_stream():
            return
        self._start_loop()

    def _start_stream(self) -> bool:
        try:
            self._proc = subprocess.Popen(
                ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits",
                 "-lms", str(self.interval_ms)],
                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        except OSError:
            self._proc = None
            return False
        self._thread = threading.Thread(target=self._read_stream, daemon=True)
        self._thread.start()
        deadline = time.perf_counter() + 2.0
        while time.perf_counter() < deadline and not self.samples:
            time.sleep(0.05)
        if self.samples:
            self.mode = "nvidia-smi -lms stream"
            return True
        self._kill_proc()
        return False

    def _read_stream(self) -> None:
        proc = self._proc
        if proc is None or proc.stdout is None:
            return
        for line in proc.stdout:
            v = parse_mem_line(line)
            if v is not None:
                self.samples.append((time.perf_counter(), v))
            if self._stop.is_set():
                break

    def _start_loop(self) -> None:
        self.mode = "nvidia-smi call loop"
        self._thread = threading.Thread(target=self._read_loop, daemon=True)
        self._thread.start()

    def _read_loop(self) -> None:
        while not self._stop.is_set():
            v = self.reader()
            if v is not None:
                self.samples.append((time.perf_counter(), v))
            self._stop.wait(self.interval_ms / 1000.0)

    def _kill_proc(self) -> None:
        if self._proc is not None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=5)
            except subprocess.SubprocessError:
                self._proc.kill()
            self._proc = None

    def peak(self, t0: float, t1: float) -> int | None:
        return peak_in_window(list(self.samples), t0, t1)

    def stop(self) -> None:
        self._stop.set()
        self._kill_proc()
        if self._thread is not None:
            self._thread.join(timeout=5)


def measure(run_fn, b: int, n: int, reps: int, chk: Checker, name: str) -> dict:
    """
    One (scenario, b) cell. run_fn(n_new) -> (seconds, [new tokens per request]).

    Untimed warm-up of the full N-token run first (CUDA graph capture, kernel autotune,
    allocator growth all happen there), then `reps` interleaved (T_1, T_N) pairs. Every run's
    per-request token counts are checked to equal exactly what was asked for.
    """
    _, counts = run_fn(n)
    chk.check(f"{name} warmup len", counts == [n] * b, f"counts={counts} want {n} x {b}")
    t1_s: list[float] = []
    tn_s: list[float] = []
    ok = True
    for _ in range(reps):
        dt1, c1 = run_fn(1)
        dtn, cn = run_fn(n)
        ok = ok and c1 == [1] * b and cn == [n] * b
        t1_s.append(dt1)
        tn_s.append(dtn)
    chk.check(f"{name} exact lengths", ok, f"{reps} reps, every request 1 and {n} tokens")
    return {"t1_s": t1_s, "tn_s": tn_s, **derive_metrics(t1_s, tn_s, b, n)}


# -- report ------------------------------------------------------------------------------


def _fmt(x: float | None, digits: int = 1) -> str:
    return "n/a" if x is None else f"{x:.{digits}f}"


def _ratio(num: float | None, den: float | None) -> str:
    if num is None or den is None or den == 0:
        return "n/a"
    return f"{num / den:.2f}x"


def _index_results(payload: dict) -> dict[tuple[str, int], dict]:
    return {(r["scenario"], int(r["b"])): r for r in payload["results"]}


def check_comparable(hf: dict, trt: dict) -> list[str]:
    """Reasons the two result files must not be put in one table (empty list: comparable)."""
    problems = []
    for tag, p in (("hf", hf), ("trt", trt)):
        failed = [c["name"] for c in p.get("checks", []) if not c.get("ok")]
        if failed:
            problems.append(f"{tag}: {len(failed)} failed checks, first: {failed[0]}")
    if hf.get("prompt_sha256") != trt.get("prompt_sha256"):
        problems.append("prompt hashes differ: the two runs did not use identical prompts "
                        f"(hf={str(hf.get('prompt_sha256'))[:12]} "
                        f"trt={str(trt.get('prompt_sha256'))[:12]})")
    for key in ("new_tokens", "reps"):
        a, b = hf["method"].get(key), trt["method"].get(key)
        if a != b:
            problems.append(f"method.{key} differs: hf={a} trt={b}")
    return problems


def render_report(hf: dict, trt: dict) -> str:
    """Markdown report from two result dicts; raises ValueError if they are not comparable."""
    problems = check_comparable(hf, trt)
    if problems:
        raise ValueError("cannot build the report: " + "; ".join(problems))
    hi, ti = _index_results(hf), _index_results(trt)
    n = hf["method"]["new_tokens"]
    reps = hf["method"]["reps"]
    env_h, env_t = hf["environment"], trt["environment"]
    lines = ["# Benchmark: HF Transformers NF4 vs TensorRT-LLM FP8", ""]
    lines.append(f"Hardware: {env_h.get('gpu')} (16 GB), driver {env_h.get('driver')}, "
                 f"host {env_h.get('os')}; TensorRT-LLM ran in the NGC container under WSL2 "
                 f"({env_t.get('os')}). Desktop session active on the same GPU.")
    lines.append("")
    lines.append(f"- HF: transformers {env_h.get('transformers')}, bitsandbytes "
                 f"{env_h.get('bitsandbytes')}, torch {env_h.get('torch')}, model "
                 f"`{env_h.get('model')}`, NF4 + double quant, bf16 compute, sdpa.")
    lines.append(f"- TRT-LLM: {env_t.get('tensorrt_llm')}, torch {env_t.get('torch')}, model "
                 f"`{env_t.get('model')}`, quantisation `{env_t.get('quantization')}`.")
    lines.append(f"- Prompts (identical token ids, sha256 `{hf['prompt_sha256'][:16]}`):")
    for name, st in hf["prompts"].items():
        t = st["tokens"]
        lines.append(f"  - `{name}`: {st['n']} prompts, {t['min']}/{_fmt(t['median'], 0)}/"
                     f"{t['max']} tokens (min/median/max)")
    lines.append("")
    mh, mt = hf["memory"], trt["memory"]
    lines.append(f"Load: HF {_fmt(mh.get('load_s'))} s, TRT-LLM {_fmt(mt.get('load_s'))} s. "
                 f"GPU memory.used idle before load: HF {mh.get('idle_before_load_mib')} MiB, "
                 f"TRT {mt.get('idle_before_load_mib')} MiB; after load: "
                 f"HF {mh.get('after_load_mib')} MiB, TRT {mt.get('after_load_mib')} MiB.")
    lines.append("")
    lines.append(f"Method: greedy decoding, exactly {n} new tokens per request on both "
                 f"backends (forced), median of {reps} timed runs after one warm-up. "
                 f"TTFT = median time to generate 1 token for the whole batch. Decode tok/s "
                 f"= b*({n}-1)/(T_{n} - T_1), aggregate over the batch; per-sequence is that "
                 f"divided by b. A batch of size b is the scenario's six prompts cycled to "
                 f"length b. HF pads on the left to the longest prompt; TRT-LLM batches "
                 f"in-flight without padding, KV block reuse off. Peak MiB is the maximum "
                 f"nvidia-smi memory.used seen in the (scenario, b) window "
                 f"(includes the desktop).")
    lines.append("")
    for scen in hf["method"]["scenarios"]:
        if scen not in trt["method"]["scenarios"]:
            continue
        bs = sorted({b for (s, b) in hi if s == scen} & {b for (s, b) in ti if s == scen})
        lines.append(f"## Scenario `{scen}`")
        lines.append("")
        lines.append("| b | TTFT HF (ms) | TTFT TRT (ms) | TTFT speedup | decode HF (tok/s) | "
                     "decode TRT (tok/s) | decode speedup | e2e HF (s) | e2e TRT (s) | "
                     "e2e speedup | peak HF (MiB) | peak TRT (MiB) |")
        lines.append("|" + "---|" * 12)
        for b in bs:
            h, t = hi[(scen, b)], ti[(scen, b)]
            lines.append(
                f"| {b} | {_fmt(h['ttft_ms'])} | {_fmt(t['ttft_ms'])} | "
                f"{_ratio(h['ttft_ms'], t['ttft_ms'])} | {_fmt(h['decode_tok_s'])} | "
                f"{_fmt(t['decode_tok_s'])} | {_ratio(t['decode_tok_s'], h['decode_tok_s'])} | "
                f"{_fmt(h['e2e_s'], 2)} | {_fmt(t['e2e_s'], 2)} | "
                f"{_ratio(h['e2e_s'], t['e2e_s'])} | {h['peak_mib']} | {t['peak_mib']} |")
        lines.append("")
        lines.append("| b | per-seq HF (tok/s) | per-seq TRT (tok/s) | total HF (tok/s) | "
                     "total TRT (tok/s) |")
        lines.append("|" + "---|" * 5)
        for b in bs:
            h, t = hi[(scen, b)], ti[(scen, b)]
            lines.append(f"| {b} | {_fmt(h['per_seq_decode_tok_s'])} | "
                         f"{_fmt(t['per_seq_decode_tok_s'])} | {_fmt(h['total_tok_s'])} | "
                         f"{_fmt(t['total_tok_s'])} |")
        lines.append("")
    lines.append("Speedups: TTFT and e2e are HF time / TRT time, decode is TRT rate / HF "
                 "rate, so a value above 1 always means TensorRT-LLM is faster.")
    lines.append("")
    lines.append("## Caveats")
    lines.append("")
    lines.append("- The runtime and the weight format change together: NF4 "
                 "(bitsandbytes, dequantise-then-matmul) vs FP8 (ModelOpt, FP8 tensor "
                 "cores). bf16 weights (16 GB) do not fit the 16 GB card, so an "
                 "NF4-vs-FP8 split inside one runtime was not possible here. The speedup "
                 "is the speedup of the *pair*, not of the compiler alone.")
    lines.append("- TRT-LLM preallocates its KV cache pool (a fixed fraction of the memory "
                 "free after the weights), so its peak MiB is a reservation and is nearly "
                 "constant across b; HF grows its cache on demand.")
    lines.append("- The medians are within one run; between separate runs the decode rate "
                 "moved more, because GPU boost clocks are not locked (locking needs admin "
                 "rights); see docs/LIMITATIONS.md for the measured spread. Treat "
                 "differences of 10-15% between cells as noise; the speedups are far "
                 "larger than that.")
    lines.append("- One GPU, one machine, one model, six prompts per scenario, "
                 f"{reps} repetitions: the medians are stable, but they are not a "
                 "population statistic. Greedy output is not guaranteed identical across "
                 "the two quantisations; lengths are forced so that throughput does not "
                 "depend on it.")
    lines.append("")
    return "\n".join(lines)


# --------------------------------------------------------------------------------------
# Environment probes
# --------------------------------------------------------------------------------------


def windows_name(version: str) -> str:
    """
    "10.0.26200" -> "Windows 11 (build 26200)". platform.release() says "10" on Windows 11
    too, because Microsoft kept the 10.0 version number; the build number (>= 22000 is
    Windows 11) is the reliable signal. A malformed string falls back to "Windows".
    """
    parts = version.split(".")
    try:
        build = int(parts[2])
    except (IndexError, ValueError):
        return "Windows"
    return f"{'Windows 11' if build >= 22000 else 'Windows 10'} (build {build})"


def os_description() -> str:
    """OS string; flags WSL (platform.release contains 'microsoft') because it matters here."""
    if platform.system() == "Windows":
        return windows_name(platform.version())
    text = f"{platform.system()} {platform.release()}"
    if "microsoft" in platform.release().lower():
        text += " (WSL2)"
    return text


def base_environment(cfg: BenchConfig) -> dict:
    return {"gpu": nvidia_smi("name"), "driver": nvidia_smi("driver_version"),
            "gpu_memory_total_mib": nvidia_smi("memory.total"), "os": os_description(),
            "python": platform.python_version(), "model": cfg.resolved_model,
            "quantization": read_quant_block(cfg.resolved_model)
            if cfg.backend == "trtllm" else "bitsandbytes nf4, double_quant, bf16 compute"}


def lib_version(name: str) -> str:
    try:
        return str(__import__(name).__version__)
    except Exception:                                        # noqa: BLE001 - report, don't crash
        return "unavailable"


# --------------------------------------------------------------------------------------
# Prompts
# --------------------------------------------------------------------------------------


def build_scenarios(cfg: BenchConfig, tok, chk: Checker) -> dict[str, list[list[int]]]:
    """
    {scenario: [token ids, one list per question, in question order]} for ALL scenarios.

    All scenarios are always built (and hashed) even if --scenarios selects one, so the hash
    in the JSON identifies the full prompt set and two files stay comparable.
    """
    ablation = json.loads(Path(cfg.ablation).read_text(encoding="utf-8"))
    gcfg = GenerateConfig(model=cfg.resolved_model, ablation=cfg.ablation, chunks=cfg.chunks,
                          meta=cfg.meta, configs=sorted(set(SCENARIOS.values())),
                          max_new_tokens=cfg.new_tokens, max_seq_len=cfg.max_seq_len)
    prompts = build_prompts(gcfg, ablation, tok, chk)
    out: dict[str, list[list[int]]] = {}
    for scen, config in SCENARIOS.items():
        sel = sorted((p for p in prompts if p["config"] == config), key=lambda p: p["q"])
        out[scen] = [p["ids"] for p in sel]
    return out


def describe_prompts(scenario_ids: dict[str, list[list[int]]]) -> dict:
    stats = {}
    for scen, ids in scenario_ids.items():
        st = token_stats([len(x) for x in ids])
        stats[scen] = {"n": len(ids), "tokens": st, "sha256": prompt_hash({scen: ids})}
        print(f"PROMPTS scenario={scen} n={len(ids)} tokens min={st['min']} "
              f"median={st['median']:.0f} max={st['max']}")
    return stats


# --------------------------------------------------------------------------------------
# HF backend (heavy imports inside)
# --------------------------------------------------------------------------------------


def hf_load(cfg: BenchConfig):
    """Same BitsAndBytesConfig as src/rag/pipeline.load_model; PEFT only when --adapter."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_use_double_quant=True,
                             bnb_4bit_compute_dtype=torch.bfloat16)
    tok = AutoTokenizer.from_pretrained(cfg.resolved_model)
    model = AutoModelForCausalLM.from_pretrained(
        cfg.resolved_model, quantization_config=bnb, device_map={"": 0},
        attn_implementation="sdpa")
    if cfg.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, cfg.adapter)
    model.eval()
    return model, tok


def left_pad(batch_ids: list[list[int]], pad_id: int) -> tuple[list[list[int]], list[list[int]]]:
    """Left-pad to the longest prompt; returns (input_ids, attention_mask) as lists."""
    longest = max(len(x) for x in batch_ids)
    ids = [[pad_id] * (longest - len(x)) + x for x in batch_ids]
    mask = [[0] * (longest - len(x)) + [1] * len(x) for x in batch_ids]
    return ids, mask


def run_hf(cfg: BenchConfig, chk: Checker) -> dict:
    import torch
    import transformers

    print(f"config      {cfg}")
    idle = gpu_mem_used_mib()
    poller = MemoryPoller()
    poller.start()
    print(f"poller      {poller.mode}")
    try:
        t0 = time.perf_counter()
        model, tok = hf_load(cfg)
        torch.cuda.synchronize()
        load_s = time.perf_counter() - t0
        time.sleep(0.3)
        after = gpu_mem_used_mib()
        print(f"load        {load_s:.1f}s; nvidia-smi memory.used idle={idle} MiB "
              f"after load={after} MiB; torch allocated="
              f"{torch.cuda.memory_allocated() / 2**20:.0f} MiB")

        eot_id = tok.convert_tokens_to_ids(EOT_TOKEN)
        chk.check("eot id", eot_id == EOT_ID, f"{EOT_TOKEN} -> {eot_id}")
        scenario_ids = build_scenarios(cfg, tok, chk)
        prompt_stats = describe_prompts(scenario_ids)
        if not chk.all_ok:
            print("ABORT: pre-flight checks failed, nothing measured")
            return {}
        stop_set = stop_ids(tok.eos_token_id, eot_id)
        pad_id = tok.eos_token_id
        device = model.device

        results: list[dict] = []
        for scen in cfg.scenarios:
            for b in cfg.batch_sizes:
                batch = cycle_batch(scenario_ids[scen], b)
                ids, mask = left_pad(batch, pad_id)
                input_ids = torch.tensor(ids, device=device)
                attn = torch.tensor(mask, device=device)
                prompt_len = input_ids.shape[1]
                stray_stop = []

                def run_fn(n_new: int, input_ids=input_ids, attn=attn, prompt_len=prompt_len,
                           stray_stop=stray_stop) -> tuple[float, list[int]]:
                    torch.cuda.synchronize()
                    t = time.perf_counter()
                    with torch.inference_mode():
                        out = model.generate(
                            input_ids=input_ids, attention_mask=attn, do_sample=False,
                            max_new_tokens=n_new, min_new_tokens=n_new,
                            eos_token_id=stop_set, pad_token_id=pad_id)
                    torch.cuda.synchronize()
                    dt = time.perf_counter() - t
                    new = out[:, prompt_len:]
                    stray_stop.append(bool(torch.isin(
                        new[:, :-1], torch.tensor(stop_set, device=new.device)).any()))
                    return dt, [new.shape[1]] * new.shape[0]

                name = f"{scen} b={b}"
                # The torch caching allocator keeps freed blocks reserved, and nvidia-smi
                # sees reserved memory, not what a cell needs. Without this the peak is
                # cumulative (a short b=1 cell reads the leftover of the big RAG cells) and
                # depends on cell order. Release the cache, let nvidia-smi catch up, and
                # record the baseline the cell starts from.
                gc.collect()
                torch.cuda.empty_cache()
                time.sleep(0.3)
                cell_start_mib = gpu_mem_used_mib()
                torch.cuda.reset_peak_memory_stats()
                w0 = time.perf_counter()
                cell = measure(run_fn, b, cfg.new_tokens, cfg.reps, chk, name)
                w1 = time.perf_counter()
                chk.check(f"{name} no early stop token", not any(stray_stop),
                          "no stop id before the last position of any request")
                cell.update(scenario=scen, b=b, padded_prompt_tokens=prompt_len,
                            prompt_tokens=[len(x) for x in batch],
                            peak_mib=poller.peak(w0, w1), cell_start_mib=cell_start_mib,
                            torch_peak_allocated_mib=round(
                                torch.cuda.max_memory_allocated() / 2**20),
                            torch_peak_reserved_mib=round(
                                torch.cuda.max_memory_reserved() / 2**20))
                results.append(cell)
                print_bench("hf", cell)
        return {"results": results, "prompts": prompt_stats,
                "prompt_sha256": prompt_hash(scenario_ids),
                "memory": {"idle_before_load_mib": idle, "after_load_mib": after,
                           "load_s": load_s, "poller": poller.mode},
                "environment": {**base_environment(cfg), "torch": torch.__version__,
                                "cuda": torch.version.cuda,
                                "transformers": transformers.__version__,
                                "bitsandbytes": lib_version("bitsandbytes"),
                                "peft": lib_version("peft") if cfg.adapter else None,
                                "adapter": cfg.adapter, "attn_implementation": "sdpa",
                                "compute_dtype": "bfloat16"}}
    finally:
        poller.stop()


# --------------------------------------------------------------------------------------
# TensorRT-LLM backend (heavy imports inside)
# --------------------------------------------------------------------------------------


def read_back_settings(llm) -> dict:
    """
    What the engine says it is running with, read from llm.args instead of assumed.

    Field names differ between releases, so every field is read with getattr and rendered
    to text; a missing field is reported as "absent", never guessed.
    """
    args = getattr(llm, "args", None)
    wanted = ("max_batch_size", "max_num_tokens", "max_seq_len", "max_beam_width",
              "enable_chunked_prefill", "cuda_graph_config", "scheduler_config",
              "disable_overlap_scheduler", "attn_backend", "kv_cache_config",
              "enable_attention_dp", "dtype")
    out = {}
    for key in wanted:
        if args is None or not hasattr(args, key):
            out[key] = "absent"
        else:
            out[key] = str(getattr(args, key))
    return out


def run_trtllm(cfg: BenchConfig, chk: Checker) -> dict:
    from transformers import AutoTokenizer

    print(f"config      {cfg}")
    import tensorrt_llm
    import torch
    from tensorrt_llm import LLM, KvCacheConfig, SamplingParams

    tok = AutoTokenizer.from_pretrained(cfg.resolved_model)
    eot_id = tok.convert_tokens_to_ids(EOT_TOKEN)
    chk.check("eot id", eot_id == EOT_ID, f"{EOT_TOKEN} -> {eot_id}")
    scenario_ids = build_scenarios(cfg, tok, chk)
    prompt_stats = describe_prompts(scenario_ids)
    if not chk.all_ok:
        print("ABORT: pre-flight checks failed, nothing measured")
        return {}

    biggest = max(cfg.batch_sizes)
    worst_batch = max(sum(len(x) for x in cycle_batch(scenario_ids[s], biggest))
                      for s in cfg.scenarios)
    chk.check("max_num_tokens holds the biggest prefill batch",
              cfg.max_num_tokens >= worst_batch,
              f"max_num_tokens={cfg.max_num_tokens} vs largest batch prompt total="
              f"{worst_batch} (b={biggest})")
    if not chk.all_ok:
        print("ABORT: pre-flight checks failed, nothing measured")
        return {}

    # ignore_eos forces the length; max_tokens caps it. end_id/pad_id explicit as in
    # generate.py so the library does not derive its own stop ids from generation_config.
    def sampling(n_new: int):
        return SamplingParams(max_tokens=n_new, ignore_eos=True, temperature=0.0, top_k=1,
                              end_id=eot_id, pad_id=eot_id)

    kv = KvCacheConfig(free_gpu_memory_fraction=cfg.kv_mem_fraction, enable_block_reuse=False)

    idle = gpu_mem_used_mib()
    poller = MemoryPoller()
    poller.start()
    print(f"poller      {poller.mode}")
    llm = None
    try:
        t0 = time.perf_counter()
        llm = LLM(model=cfg.resolved_model, kv_cache_config=kv, max_seq_len=cfg.max_seq_len,
                  max_batch_size=biggest, max_num_tokens=cfg.max_num_tokens)
        load_s = time.perf_counter() - t0
        time.sleep(0.3)
        after = gpu_mem_used_mib()
        print(f"load        {load_s:.1f}s; nvidia-smi memory.used idle={idle} MiB "
              f"after load={after} MiB")
        settings = read_back_settings(llm)
        for k, v in settings.items():
            print(f"SETTING {k}={v}")

        results: list[dict] = []
        for scen in cfg.scenarios:
            for b in cfg.batch_sizes:
                batch = cycle_batch(scenario_ids[scen], b)
                inputs = [{"prompt_token_ids": ids} for ids in batch]
                echoed_ok: list[bool] = []

                def run_fn(n_new: int, inputs=inputs, batch=batch,
                           echoed_ok=echoed_ok) -> tuple[float, list[int]]:
                    t = time.perf_counter()
                    outs = llm.generate(inputs, sampling(n_new), use_tqdm=False)
                    dt = time.perf_counter() - t
                    if not isinstance(outs, list):
                        outs = [outs]
                    echoed = [getattr(o, "prompt_token_ids", None) for o in outs]
                    if not echoed_ok and all(e is not None for e in echoed):
                        echoed_ok.append(all(list(e) == ids for e, ids in zip(echoed, batch)))
                    return dt, [len(o.outputs[0].token_ids) for o in outs]

                name = f"{scen} b={b}"
                # Same reading as the HF side (memory.used just before the cell) for
                # symmetry; no empty_cache here, the engine owns its memory pool.
                cell_start_mib = gpu_mem_used_mib()
                w0 = time.perf_counter()
                cell = measure(run_fn, b, cfg.new_tokens, cfg.reps, chk, name)
                w1 = time.perf_counter()
                if echoed_ok:
                    chk.check(f"{name} engine prompt ids", echoed_ok[0],
                              "ids echoed by the engine equal ours")
                cell.update(scenario=scen, b=b, padded_prompt_tokens=None,
                            prompt_tokens=[len(x) for x in batch],
                            peak_mib=poller.peak(w0, w1), cell_start_mib=cell_start_mib)
                results.append(cell)
                print_bench("trtllm", cell)
        return {"results": results, "prompts": prompt_stats,
                "prompt_sha256": prompt_hash(scenario_ids),
                "memory": {"idle_before_load_mib": idle, "after_load_mib": after,
                           "load_s": load_s, "poller": poller.mode},
                "environment": {**base_environment(cfg), "torch": torch.__version__,
                                "cuda": torch.version.cuda,
                                "tensorrt_llm": tensorrt_llm.__version__,
                                "image_env": {k: os.environ[k] for k in
                                              ("TRTLLM_IMAGE", "NVIDIA_PYTORCH_VERSION",
                                               "NVIDIA_BUILD_ID") if k in os.environ} or None,
                                "kv_cache_free_gpu_memory_fraction": cfg.kv_mem_fraction,
                                "kv_cache_enable_block_reuse": False,
                                "max_seq_len": cfg.max_seq_len,
                                "max_batch_size": biggest,
                                "max_num_tokens": cfg.max_num_tokens,
                                "engine_settings": settings}}
    finally:
        poller.stop()
        if llm is not None:
            llm.shutdown()


# --------------------------------------------------------------------------------------
# Driver
# --------------------------------------------------------------------------------------


def print_bench(backend: str, cell: dict) -> None:
    def f(x, d=1):
        return "n/a" if x is None else f"{x:.{d}f}"
    print(f"BENCH backend={backend} scenario={cell['scenario']} b={cell['b']} "
          f"ttft_ms={f(cell['ttft_ms'])} decode_tok_s={f(cell['decode_tok_s'])} "
          f"per_seq={f(cell['per_seq_decode_tok_s'])} e2e_s={f(cell['e2e_s'], 2)} "
          f"cell_start_mib={cell.get('cell_start_mib')} peak_mib={cell['peak_mib']}")


def run_backend(cfg: BenchConfig) -> bool:
    chk = Checker()
    bad = [s for s in cfg.scenarios if s not in SCENARIOS]
    if bad:
        print(f"ERROR: unknown scenarios {bad}; choose from {list(SCENARIOS)}")
        return False
    if cfg.new_tokens < 2:
        print("ERROR: --new-tokens must be >= 2")
        return False
    data = run_hf(cfg, chk) if cfg.backend == "hf" else run_trtllm(cfg, chk)
    if not data:
        return False

    # Sanity: aggregate decode throughput should rise with b (batching amortises the weight
    # reads). A violation is printed, not "fixed": it is a finding, not a bug.
    for scen in cfg.scenarios:
        rows = sorted((r for r in data["results"] if r["scenario"] == scen),
                      key=lambda r: r["b"])
        rates = [r["decode_tok_s"] for r in rows]
        if len(rows) > 1 and all(x is not None for x in rates):
            mono = all(a < b for a, b in pairwise(rates))
            print(f"SANITY decode_tok_s increases with b scenario={scen} "
                  f"{'PASS' if mono else 'FAIL'} ({', '.join(f'{x:.1f}' for x in rates)})")

    n_fail = sum(1 for r in chk.results if not r["ok"])
    print(f"CHECKS {len(chk.results) - n_fail}/{len(chk.results)} PASS")
    payload = {
        "backend": cfg.label, "label": BACKENDS[cfg.label],
        "method": {"new_tokens": cfg.new_tokens, "reps": cfg.reps, "warmup_runs": 1,
                   "batch_sizes": cfg.batch_sizes, "scenarios": cfg.scenarios,
                   "decoding": "greedy, forced length", "statistic": "median"},
        "checks": chk.results, **data}
    if cfg.save:
        out = Path(cfg.out or DEFAULT_OUTS[cfg.label])
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"SAVE        {out}")
    return chk.all_ok


def run_report(cfg: BenchConfig) -> bool:
    payloads = {}
    for tag, path in (("HF", cfg.hf_json), ("TRT", cfg.trt_json)):
        p = Path(path)
        if not p.exists():
            print(f"ERROR: {tag} results missing: {p} (run the {tag} backend first)")
            return False
        payloads[tag] = json.loads(p.read_text(encoding="utf-8"))
    try:
        text = render_report(payloads["HF"], payloads["TRT"])
    except ValueError as e:
        print(f"ERROR: {e}")
        return False
    out = Path(cfg.out or DEFAULT_REPORT)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    print(f"REPORT      {out} (prompt sha256 {payloads['HF']['prompt_sha256'][:16]})")
    return True


def main(argv: list[str] | None = None) -> int:
    d = BenchConfig()
    ap = argparse.ArgumentParser(
        description="HF NF4 vs TensorRT-LLM FP8: TTFT, decode tok/s, e2e, GPU memory.")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--backend", choices=["hf", "trtllm"], help="run one backend")
    mode.add_argument("--report", action="store_true",
                      help="merge both result JSONs into a markdown table (no GPU)")
    ap.add_argument("--model", default=None,
                    help=f"hf: {HF_MERGED} (merged bf16, loaded as NF4); with --adapter: "
                         f"{HF_BASE}; trtllm: {TRT_MODEL}")
    ap.add_argument("--adapter", nargs="?", const=DEFAULT_ADAPTER, default=None,
                    help="hf only: also/instead load base NF4 + this PEFT adapter "
                         f"(default dir {DEFAULT_ADAPTER}); writes bench_hf_nf4_peft.json")
    ap.add_argument("--ablation", default=d.ablation)
    ap.add_argument("--batch-sizes", default=",".join(map(str, d.batch_sizes)))
    ap.add_argument("--scenarios", default=",".join(d.scenarios),
                    help="comma list from: " + ",".join(SCENARIOS))
    ap.add_argument("--new-tokens", type=int, default=d.new_tokens)
    ap.add_argument("--reps", type=int, default=d.reps)
    ap.add_argument("--kv-mem-fraction", type=float, default=d.kv_mem_fraction,
                    help="trtllm: fraction of free memory after the weights given to KV cache")
    ap.add_argument("--max-seq-len", type=int, default=d.max_seq_len)
    ap.add_argument("--max-num-tokens", type=int, default=d.max_num_tokens,
                    help="trtllm: per-iteration token budget; must hold a b=8 RAG prefill")
    ap.add_argument("--out", default=None,
                    help="backend run: result JSON (default benchmarks/bench_<label>.json); "
                         f"report: markdown path (default {DEFAULT_REPORT})")
    ap.add_argument("--no-save", action="store_true")
    ap.add_argument("--hf-json", default=d.hf_json, help="report input: HF results")
    ap.add_argument("--trt-json", default=d.trt_json, help="report input: TRT results")
    args = ap.parse_args(argv)
    if args.adapter and args.backend != "hf":
        ap.error("--adapter only applies to --backend hf")
    cfg = BenchConfig(
        backend=args.backend or "hf", model=args.model, adapter=args.adapter,
        ablation=args.ablation,
        batch_sizes=[int(x) for x in args.batch_sizes.split(",") if x.strip()],
        scenarios=[s.strip() for s in args.scenarios.split(",") if s.strip()],
        new_tokens=args.new_tokens, reps=args.reps, kv_mem_fraction=args.kv_mem_fraction,
        max_seq_len=args.max_seq_len, max_num_tokens=args.max_num_tokens, out=args.out,
        save=not args.no_save, hf_json=args.hf_json, trt_json=args.trt_json)
    ok = run_report(cfg) if args.report else run_backend(cfg)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
