"""
Calibrate and quantise the merged Llama-3-8B to FP8 with NVIDIA ModelOpt, then export a
Hugging Face checkpoint that TensorRT-LLM 1.4 loads directly.

Why this exists: TensorRT-LLM 1.4 has no engine-build step any more (no trtllm-build, no
convert_checkpoint.py). It loads an HF checkpoint and detects the quantisation from the
metadata ModelOpt writes next to the weights (hf_quant_config.json and the
quantization_config entry in config.json). So "building the engine" is now this script.

Why FP8 first, not NVFP4 or INT4-AWQ:
  * Fidelity of exact strings. The whole project rests on "fine-tuning teaches form,
    retrieval supplies facts": answers must reproduce strings such as
    python3-colcon-common-extensions character by character. FP8 E4M3 keeps 3 mantissa bits
    per weight and per activation; 4-bit formats keep 1-2 and have shown more drift. We
    measure FP8 first and only go lower if memory forces it.
  * Size. 8B parameters at 1 byte is ~8.5 GB (the embedding and lm_head stay bf16), so the
    weights fit a 16 GB card with room left for the KV cache. bf16 (~16 GB) does not.
  * Hardware. Blackwell (sm_120) has native FP8 tensor cores, so FP8 is a speed-up and not
    only a compression format.

Why calibration exists: FP8 E4M3 can represent magnitudes up to 448 only. Weights are
known, so their scale is read from the tensor (scale = amax / 448, per tensor). Activations
are not known until data flows through, so we run a forward loop, record the largest
absolute value ("amax") each linear layer's input reaches, and freeze scale = amax / 448.
Too small an amax clips outliers (a clipped activation changes the answer); too large
wastes the few mantissa bits on a range that is never used.

Why ROS2 chunks are the calibration data: activation ranges depend on the text. The model
will be asked about ROS2 (colcon, rclpy, launch files, YAML, shell commands), whose token
statistics differ from generic web text, and the tuned weights shifted in that direction.
Calibrating on the same corpus the model serves gives in-domain ranges. Chunks are
truncated to --calib-seq-len tokens and run at batch 1 so no padding token pollutes amax.

Why offload: bf16 weights are ~16 GB and the card has 16 GB (a few hundred MB are held
by the desktop). We load with device_map="auto" and a max_memory cap: the layers that do
not fit stay in CPU RAM and accelerate streams them to the GPU for each forward pass.
ModelOpt supports this (it materialises offloaded weights while calibrating weights, and
its HF exporter has a streaming path for offloaded models that writes one layer at a time).
--device-map cpu is the fallback if the offloaded path breaks: everything on CPU, slow but
simple.

Everything is measured: calibration token lengths, the number of enabled quantizers per
kind, min/median/max/zero/NaN/inf of amax, the files written, elapsed time per phase, peak
GPU memory and peak host RSS. Failed checks exit non-zero before anything is exported.

Run (inside the TRT-LLM container, see scripts/trtllm.sh):
    bash scripts/trtllm.sh python3 src/trtllm/quantize.py --calib-size 4 --calib-seq-len 64 \
        --out /llm/quant/smoke-fp8                       # smoke test
    bash scripts/trtllm.sh python3 src/trtllm/quantize.py   # full: 128 chunks x 512 tokens
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import random
import shutil
import statistics
import sys
import time
from dataclasses import dataclass
from pathlib import Path

DEFAULT_MODEL = "/llm/merged/llama3-8b-ros2-bf16"
DEFAULT_OUT = "/llm/quant/llama3-8b-ros2-fp8"
DEFAULT_CHUNKS = "data/processed/chunks.jsonl"
QFORMATS = ("fp8", "nvfp4", "int4_awq")
# Names of the ModelOpt config objects in modelopt.torch.quantization.
QFORMAT_TO_CFG = {"fp8": "FP8_DEFAULT_CFG", "nvfp4": "NVFP4_DEFAULT_CFG", "int4_awq": "INT4_AWQ_CFG"}
# q, k, v, o, gate, up, down.
PROJECTIONS_PER_LAYER = 7
TOKENIZER_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "generation_config.json",
)


@dataclass
class QuantizeConfig:
    model: str = DEFAULT_MODEL
    out: str = DEFAULT_OUT
    qformat: str = "fp8"
    calib_chunks: str = DEFAULT_CHUNKS
    calib_size: int = 128
    calib_seq_len: int = 512
    seed: int = 0
    device_map: str = "auto"
    # accelerate's max_memory bounds the *weights* placed on a device. The GPU also needs
    # room for activations, CUDA context and the layer being streamed in, and Windows
    # already holds ~2.4 GB for the desktop, hence 12 and not 15.
    gpu_mem_gib: float = 12.0
    cpu_mem_gib: float = 18.0


# --------------------------------------------------------------------------------------
# Pure helpers (no torch, no modelopt: unit-tested on the host)
# --------------------------------------------------------------------------------------


def sample_calibration_texts(path: str | Path, n: int, seed: int) -> list[str]:
    """Seeded random sample of n non-empty chunk texts from a JSONL file ("text" field).

    Deterministic for a given (file, n, seed): the quantised checkpoint must be
    reproducible, and a different sample is one --seed away. If the file has fewer than
    n usable chunks, all of them are returned.
    """
    texts: list[str] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            text = json.loads(line).get("text", "")
            if isinstance(text, str) and text.strip():
                texts.append(text)
    rng = random.Random(seed)
    return rng.sample(texts, min(n, len(texts)))


def build_max_memory(gpu_gib: float, cpu_gib: float) -> dict:
    """accelerate max_memory dict: {0: "12GiB", "cpu": "18GiB"} (single GPU)."""
    return {0: f"{gpu_gib:g}GiB", "cpu": f"{cpu_gib:g}GiB"}


def length_stats(lengths: list[int]) -> dict:
    """min / median / max of a list of ints (the style used for every data step here)."""
    return {"n": len(lengths), "min": min(lengths), "median": statistics.median(lengths),
            "max": max(lengths)}


@dataclass
class AmaxSummary:
    n_quantizers: int = 0
    n_values: int = 0
    n_missing: int = 0   # quantizer is enabled but never recorded an amax (never calibrated)
    n_zero: int = 0
    n_nan: int = 0
    n_inf: int = 0
    min: float = float("nan")
    median: float = float("nan")
    max: float = float("nan")

    @property
    def n_bad(self) -> int:
        return self.n_missing + self.n_zero + self.n_nan + self.n_inf


def summarize_amax(amaxes: list) -> AmaxSummary:
    """Statistics over a list of amax tensors (None = quantizer has no amax).

    min and max are over the finite values (NaN/inf are counted, not folded into the
    range, otherwise one bad value hides the rest). A scale of 0 is also a defect: a
    quantizer that never saw a non-zero value divides by zero at inference. For per-tensor
    quantizers (FP8) every tensor holds one value so "median" is the exact median; for
    block-wise formats it is the median of the per-quantizer medians, which avoids
    concatenating ~100M values.
    """
    import torch

    s = AmaxSummary(n_quantizers=len(amaxes))
    mins: list[float] = []
    maxs: list[float] = []
    medians: list[float] = []
    for a in amaxes:
        if a is None:
            s.n_missing += 1
            continue
        v = a.detach().float().cpu().flatten()
        s.n_values += v.numel()
        nan = torch.isnan(v)
        inf = torch.isinf(v)
        s.n_nan += int(nan.sum())
        s.n_inf += int(inf.sum())
        s.n_zero += int((v == 0).sum())
        finite = v[~(nan | inf)]
        if finite.numel():
            mins.append(float(finite.min()))
            maxs.append(float(finite.max()))
            medians.append(float(finite.median()))
    if mins:
        s.min = min(mins)
        s.max = max(maxs)
        s.median = statistics.median(medians)
    return s


def expected_quantized_linears(num_hidden_layers: int) -> int:
    """32 layers x 7 projections = 224 for Llama-3-8B; lm_head is excluded by the config."""
    return num_hidden_layers * PROJECTIONS_PER_LAYER


def peak_rss_gb() -> float:
    """Peak resident set size of this process in GB (Linux reports KiB, macOS bytes)."""
    import resource

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return peak / 1024**3
    return peak / 1024**2


def check(name: str, ok: bool, detail: str = "") -> bool:
    print(f"CHECK {name} {'PASS' if ok else 'FAIL'}" + (f"  ({detail})" if detail else ""))
    return ok


def fmt(x: float) -> str:
    return "nan" if isinstance(x, float) and math.isnan(x) else f"{x:.6g}"


# --------------------------------------------------------------------------------------
# Model-dependent steps (heavy imports inside)
# --------------------------------------------------------------------------------------


def tokenize_calibration(tokenizer, texts: list[str], seq_len: int) -> list:
    """Tokenise each chunk alone (batch 1), truncated to seq_len. Returns [1, T] tensors."""
    batches = []
    for t in texts:
        enc = tokenizer(t, truncation=True, max_length=seq_len, return_tensors="pt")
        batches.append(enc["input_ids"])
    return batches


def collect_quantizers(model) -> dict:
    """Group quantizer submodules by kind: {"weight": [(name, q)], "input": [...], ...}."""
    kinds: dict = {"weight": [], "input": [], "output": []}
    for name, module in model.named_modules():
        for kind in ("weight", "input", "output"):
            if name.endswith(f"{kind}_quantizer") and hasattr(module, "is_enabled"):
                kinds[kind].append((name, module))
    return kinds


def quantizer_amaxes(quantizers: list) -> list:
    """amax tensors of the enabled quantizers (None where a quantizer has no amax)."""
    out = []
    for _, q in quantizers:
        if not q.is_enabled:
            continue
        out.append(getattr(q, "amax", None))
    return out


def report_quantizers(model, expected_linears: int) -> bool:
    """Print quantizer counts and amax statistics; return True if every check passed."""
    kinds = collect_quantizers(model)
    ok = True
    summaries = {}
    for kind in ("weight", "input"):
        enabled = [(n, q) for n, q in kinds[kind] if q.is_enabled]
        print(f"quantizers  kind={kind:<6} total={len(kinds[kind])} enabled={len(enabled)}")
        summaries[kind] = summarize_amax(quantizer_amaxes(kinds[kind]))
        s = summaries[kind]
        print(f"amax        kind={kind:<6} n_quantizers={s.n_quantizers} n_values={s.n_values} "
              f"min={fmt(s.min)} median={fmt(s.median)} max={fmt(s.max)}")
        print(f"amax        kind={kind:<6} zero={s.n_zero} nan={s.n_nan} inf={s.n_inf} "
              f"missing={s.n_missing}")
    n_weight = sum(1 for _, q in kinds["weight"] if q.is_enabled)
    n_input = sum(1 for _, q in kinds["input"] if q.is_enabled)
    lm_head = [q for n, q in kinds["weight"] if n.endswith("lm_head.weight_quantizer")]
    lm_head_on = bool(lm_head) and lm_head[0].is_enabled
    print(f"lm_head quantized: {lm_head_on}")
    print(f"activation (input) quantizers enabled: {n_input}")
    ok &= check(f"quantized_linears == {expected_linears}", n_weight == expected_linears,
                f"weight quantizers enabled={n_weight}")
    bad = sum(s.n_bad for s in summaries.values())
    ok &= check("no zero/nan amax", bad == 0, f"zero/nan/inf/missing total={bad}")
    return ok


def report_export(out_dir: Path) -> bool:
    """Print files, sizes and the quantisation config written by the exporter."""
    files = sorted(p for p in out_dir.iterdir() if p.is_file())
    total = 0
    for p in files:
        size = p.stat().st_size
        total += size
        print(f"file        {p.name:<44} {size / 1024**2:>10.1f} MiB")
    print(f"total size  {total / 1024**3:.2f} GB in {len(files)} files")
    hf_quant = out_dir / "hf_quant_config.json"
    if hf_quant.exists():
        print("hf_quant_config.json:")
        print(hf_quant.read_text(encoding="utf-8"))
    cfg = json.loads((out_dir / "config.json").read_text(encoding="utf-8"))
    print("config.json quantization_config:")
    print(json.dumps(cfg.get("quantization_config"), indent=2))
    names = [p.name for p in files]
    ok = check("export has safetensors", any(n.endswith(".safetensors") for n in names))
    ok &= check("export has config.json", "config.json" in names)
    ok &= check("export has tokenizer", "tokenizer.json" in names)
    ok &= check("export has quantization metadata",
                hf_quant.exists() or cfg.get("quantization_config") is not None)
    return ok


def run(cfg: QuantizeConfig) -> bool:
    import modelopt.torch.quantization as mtq
    import torch
    from modelopt.torch.export import export_hf_checkpoint
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"config      {cfg}")
    print(f"versions    torch={torch.__version__} cuda={torch.version.cuda}")
    if cfg.device_map == "auto" and not torch.cuda.is_available():
        print("ERROR: --device-map auto needs a CUDA GPU (use --device-map cpu)")
        return False
    out_dir = Path(cfg.out)
    if out_dir.exists() and any(out_dir.iterdir()):
        print(f"ERROR: --out {out_dir} exists and is not empty; refusing to overwrite")
        return False
    timings: dict = {}

    # ---- calibration data ----
    tokenizer = AutoTokenizer.from_pretrained(cfg.model)
    texts = sample_calibration_texts(cfg.calib_chunks, cfg.calib_size, cfg.seed)
    batches = tokenize_calibration(tokenizer, texts, cfg.calib_seq_len)
    ls = length_stats([b.shape[1] for b in batches])
    print(f"calibration n={ls['n']} tokens/sample min={ls['min']} median={ls['median']} "
          f"max={ls['max']} (seed={cfg.seed}, truncated to {cfg.calib_seq_len})")
    ok = check("calibration size", ls["n"] == cfg.calib_size, f"got {ls['n']}")
    if not ok:
        return False

    # ---- load ----
    t0 = time.time()
    kwargs: dict = {"dtype": torch.bfloat16}
    if cfg.device_map == "auto":
        kwargs["device_map"] = "auto"
        kwargs["max_memory"] = build_max_memory(cfg.gpu_mem_gib, cfg.cpu_mem_gib)
    else:
        kwargs["device_map"] = "cpu"
    model = AutoModelForCausalLM.from_pretrained(cfg.model, **kwargs)
    model.eval()
    timings["load"] = time.time() - t0
    n_gpu = sum(1 for v in getattr(model, "hf_device_map", {}).values() if v == 0)
    n_cpu = sum(1 for v in getattr(model, "hf_device_map", {}).values() if v == "cpu")
    print(f"loaded      {cfg.model} in {timings['load']:.1f}s "
          f"(modules on gpu={n_gpu}, cpu={n_cpu})")
    n_layers = model.config.num_hidden_layers

    # ---- calibrate + quantise ----
    quant_cfg = getattr(mtq, QFORMAT_TO_CFG[cfg.qformat])
    first_device = next(iter(model.parameters())).device
    input_device = torch.device("cuda:0") if cfg.device_map == "auto" else first_device

    def forward_loop(m) -> None:
        # no_grad, not inference_mode: ModelOpt writes amax buffers in place during the
        # loop and inference tensors cannot be updated outside inference mode later.
        with torch.no_grad():
            for i, ids in enumerate(batches):
                m(input_ids=ids.to(input_device), use_cache=False)
                if (i + 1) % 16 == 0 or i + 1 == len(batches):
                    print(f"calibrating {i + 1}/{len(batches)}")

    t0 = time.time()
    model = mtq.quantize(model, quant_cfg, forward_loop)
    timings["calibrate"] = time.time() - t0
    print(f"quantized   format={cfg.qformat} in {timings['calibrate']:.1f}s")

    ok = report_quantizers(model, expected_quantized_linears(n_layers))
    if not ok:
        print("ABORT: quantizer checks failed, nothing exported")
        return False

    # ---- export ----
    t0 = time.time()
    export_hf_checkpoint(model, dtype=torch.bfloat16, export_dir=out_dir, max_shard_size="5GB")
    for name in TOKENIZER_FILES:
        src = Path(cfg.model) / name
        if src.exists() and not (out_dir / name).exists():
            shutil.copy2(src, out_dir / name)
    timings["export"] = time.time() - t0
    ok &= report_export(out_dir)

    # ---- resources ----
    print(f"time        load={timings['load']:.1f}s calibrate={timings['calibrate']:.1f}s "
          f"export={timings['export']:.1f}s")
    if torch.cuda.is_available():
        print(f"peak GPU    allocated={torch.cuda.max_memory_allocated() / 1024**3:.2f} GiB "
              f"reserved={torch.cuda.max_memory_reserved() / 1024**3:.2f} GiB")
    print(f"peak RSS    {peak_rss_gb():.2f} GB")

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return ok


def main(argv: list[str] | None = None) -> int:
    d = QuantizeConfig()
    ap = argparse.ArgumentParser(description="ModelOpt PTQ of the merged Llama-3-8B to HF.")
    ap.add_argument("--model", default=d.model, help="merged bf16 HF checkpoint directory")
    ap.add_argument("--out", default=d.out, help="export directory (must be empty or absent)")
    ap.add_argument("--qformat", choices=QFORMATS, default=d.qformat)
    ap.add_argument("--calib-chunks", default=d.calib_chunks, help="JSONL with a text field")
    ap.add_argument("--calib-size", type=int, default=d.calib_size)
    ap.add_argument("--calib-seq-len", type=int, default=d.calib_seq_len)
    ap.add_argument("--seed", type=int, default=d.seed)
    ap.add_argument("--device-map", choices=("auto", "cpu"), default=d.device_map,
                    help="auto: GPU + CPU offload (default); cpu: fallback, everything on CPU")
    ap.add_argument("--gpu-mem-gib", type=float, default=d.gpu_mem_gib)
    ap.add_argument("--cpu-mem-gib", type=float, default=d.cpu_mem_gib)
    args = ap.parse_args(argv)
    cfg = QuantizeConfig(
        model=args.model, out=args.out, qformat=args.qformat, calib_chunks=args.calib_chunks,
        calib_size=args.calib_size, calib_seq_len=args.calib_seq_len, seed=args.seed,
        device_map=args.device_map, gpu_mem_gib=args.gpu_mem_gib, cpu_mem_gib=args.cpu_mem_gib,
    )
    return 0 if run(cfg) else 1


if __name__ == "__main__":
    sys.exit(main())
