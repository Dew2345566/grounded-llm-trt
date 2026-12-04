"""
Merge the QLoRA adapter into the bf16 base weights, one safetensors shard at a time.

Why this exists: TensorRT-LLM compiles a plain checkpoint, not "base model + adapter".
Before Phase 4 we need a standalone model whose weights already contain the update.
For every adapted linear layer the update is  W' = W + scale * (B @ A)  with
scale = lora_alpha / r  (or lora_alpha / sqrt(r) when use_rslora is on). We do that
arithmetic ourselves on the raw tensors instead of calling peft's merge_and_unload():
the mechanics are the point, and doing it by hand lets us measure what the merge costs.

Design decisions, all deliberate:

1. Per shard, never per model. The base is 16 GB of bf16 in four shards of at most
   ~5 GB. We load one shard, patch its target tensors, write it, free it. Peak RAM is
   about one shard plus one fp32 delta (the biggest is 14336 x 4096 x 4 B = 235 MB), not
   the model. merge_shard() replaces entries of the dict it is given in place for this
   reason: a second copy of the shard would double the peak.
2. The delta is computed in fp32 and cast to bf16 exactly once. B @ A with r=16 summed
   in bf16 would lose precision before it ever meets W. So: W.float() + delta in fp32,
   then a single rounding to bf16 at the end.
3. Rounding can still eat part of the update. bf16 keeps 8 significant bits, so a weight
   near 0.02 has a spacing of roughly 1e-4; an update much smaller than that is partly
   or wholly rounded away. We measure this per module as "rounding loss":
       ||(W' - W) - delta|| / ||delta||
   0 means the whole update survived, 1 means it vanished (W' == W). This is the
   number that tells us whether bf16 is an adequate container for this adapter.
4. The adapter was trained against NF4-dequantised weights (QLoRA) but is merged here
   into the original bf16 weights. The merge arithmetic is exact, yet the merged model
   is not guaranteed to behave identically to "4-bit base + adapter": the adapter
   learned to correct on top of quantisation noise that is no longer there. The logits
   and generation checks that follow this script measure how much that matters.
5. Fail loudly. Every LoRA key must map to a base key that exists in the index, every
   target module of every layer must have LoRA weights, and each LoRA module must be
   merged exactly once. DoRA, bias terms, rank/alpha patterns, and fan_in_fan_out
   would each make this simple formula wrong, so they abort instead of merging badly.

Memory note: the first full run peaked at 12.4 GB RSS, not ~5 GB, because save_file
serialises the whole shard in memory while the loaded shard is still held. Streaming
the writes tensor by tensor is the fix if RAM gets tighter.

Only the --out directory is written. The HF cache and the adapter directory are read
only (and the script refuses an --out located inside either).
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import statistics
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

try:  # optional: only used for memory reporting
    import psutil
except ImportError:  # pragma: no cover
    psutil = None

DEFAULT_BASE = "NousResearch/Meta-Llama-3-8B-Instruct"
DEFAULT_ADAPTER = "adapter/qlora-ros2/best"
DEFAULT_OUT = "D:/llm/merged/llama3-8b-ros2-bf16"

# Files copied unchanged next to the merged shards so the folder loads on its own.
COPY_FILES = ["config.json", "generation_config.json", "model.safetensors.index.json"]
COPY_GLOBS = ["tokenizer*", "special_tokens_map.json"]

# Verification checks the DELTA path, not the full output. The update is only ~1% of
# ||W|| (median ||delta||/||W|| = 0.011), so a full-output error would hide a wrong
# scale: scale 1 instead of 2 moves y by about 0.5 * 0.011 = 0.5%, below any sensible
# threshold. Instead we compare d_merged = x (W' - W)^T with d_ref = scale * x A^T B^T.
# What a correct merge scores: the bf16 rounding noise, i.e. the module's rounding loss,
# measured at 0.07 to 0.31 (max observed). What bugs score: scale off by 2x in either
# direction gives >= 0.5, and a missing, transposed or wrong-module delta gives about 1.0.
# Threshold 0.4 sits between the two with margin on both sides.
DELTA_ERR_TOLERANCE = 0.4
# Cosine of the two delta outputs: rounding noise is nearly orthogonal to the delta, so
# a correct merge keeps the direction (expect > 0.9); a wrong-module delta gives ~0.
COSINE_MIN = 0.9

LoraPair = tuple[torch.Tensor, torch.Tensor]  # (A [r, in], B [out, r]) as fp32

_KEY_RE = re.compile(r"^(?:base_model\.model\.)?(?P<mod>.+)\.lora_(?P<ab>[AB])(?:\.[^.]+)?\.weight$")


@dataclass
class MergeConfig:
    base_model: str = DEFAULT_BASE
    adapter_dir: str = DEFAULT_ADAPTER
    out_dir: str = DEFAULT_OUT
    device: str = "cpu"


# ---------------------------------------------------------------------------
# Adapter loading
# ---------------------------------------------------------------------------

def lora_key_to_base_key(key: str) -> tuple[str, str]:
    """Map a PEFT key to (base weight key, "A" or "B").

    'base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight'
        -> ('model.layers.0.self_attn.q_proj.weight', 'A')
    PEFT wraps the model twice (PeftModel -> LoraModel), hence the doubled prefix.
    """
    m = _KEY_RE.match(key)
    if m is None:
        raise ValueError(f"not a LoRA weight key: {key!r}")
    return m.group("mod") + ".weight", m.group("ab")


def check_adapter_config(cfg: dict) -> float:
    """Validate the adapter config for the plain-LoRA merge and return the scale."""
    if cfg.get("peft_type", "LORA") != "LORA":
        raise ValueError(f"peft_type {cfg.get('peft_type')!r} is not plain LoRA")
    if cfg.get("use_dora"):
        raise ValueError("use_dora=True: DoRA needs a magnitude rescale, this merge would be wrong")
    if cfg.get("fan_in_fan_out"):
        raise ValueError("fan_in_fan_out=True: weights are stored transposed, not handled")
    if cfg.get("bias", "none") != "none" or cfg.get("lora_bias"):
        raise ValueError("adapter has bias terms, not handled")
    if cfg.get("rank_pattern") or cfg.get("alpha_pattern"):
        raise ValueError("per-module rank/alpha patterns are not handled")
    if cfg.get("modules_to_save"):
        raise ValueError("modules_to_save is set: those full weights would also need copying")
    r, alpha = cfg["r"], cfg["lora_alpha"]
    return alpha / (r ** 0.5) if cfg.get("use_rslora") else alpha / r


def scale_formula(cfg: dict) -> str:
    r, alpha = cfg["r"], cfg["lora_alpha"]
    if cfg.get("use_rslora"):
        return f"alpha/sqrt(r) = {alpha}/sqrt({r})"
    return f"alpha/r = {alpha}/{r}"


def load_lora(adapter_dir: str) -> tuple[dict[str, LoraPair], float, dict]:
    """Load the adapter as {base_key: (A, B)} in fp32, plus the scale and raw config."""
    adir = Path(adapter_dir)
    cfg = json.loads((adir / "adapter_config.json").read_text(encoding="utf-8"))
    scale = check_adapter_config(cfg)
    r = cfg["r"]

    raw = load_file(str(adir / "adapter_model.safetensors"))
    parts: dict[str, dict[str, torch.Tensor]] = {}
    for k, v in raw.items():
        base_key, ab = lora_key_to_base_key(k)
        parts.setdefault(base_key, {})[ab] = v.float()

    lora: dict[str, LoraPair] = {}
    for base_key, d in parts.items():
        if set(d) != {"A", "B"}:
            raise ValueError(f"{base_key}: expected both lora_A and lora_B, got {sorted(d)}")
        a, b = d["A"], d["B"]
        if a.ndim != 2 or b.ndim != 2 or a.shape[0] != r or b.shape[1] != r:
            raise ValueError(f"{base_key}: bad shapes A{tuple(a.shape)} B{tuple(b.shape)}, r={r}")
        lora[base_key] = (a, b)
    return lora, scale, cfg


# ---------------------------------------------------------------------------
# The merge itself
# ---------------------------------------------------------------------------

def merge_shard(
    tensors: dict[str, torch.Tensor],
    lora: dict[str, LoraPair],
    scale: float,
    device: str = "cpu",
) -> tuple[dict[str, torch.Tensor], list[dict]]:
    """Patch every LoRA-targeted weight in one shard; return (tensors, per-module stats).

    `tensors` is modified in place (target entries replaced) and returned, so the old
    bf16 weight is freed as soon as its replacement exists. Non-target tensors are the
    very same objects, hence bit-identical.
    """
    stats: list[dict] = []
    for key in list(tensors):
        if key not in lora:
            continue
        w = tensors[key]
        a, b = lora[key]
        if w.ndim != 2 or w.shape != (b.shape[0], a.shape[1]):
            raise ValueError(f"{key}: W{tuple(w.shape)} does not fit B{tuple(b.shape)} @ A{tuple(a.shape)}")
        w32 = w.to(device).float()
        delta = scale * (b.to(device) @ a.to(device))  # fp32 [out, in]
        merged = (w32 + delta).to(w.dtype)             # the single rounding step
        applied = merged.float() - w32
        d_norm = delta.norm().item()
        stats.append({
            "key": key,
            "rel_update": d_norm / max(w32.norm().item(), 1e-30),
            "rounding_loss": (applied - delta).norm().item() / d_norm if d_norm > 0 else 0.0,
        })
        tensors[key] = merged.cpu().contiguous()
        del w, w32, delta, merged, applied
    return tensors, stats


# ---------------------------------------------------------------------------
# Planning and reporting helpers
# ---------------------------------------------------------------------------

def resolve_base_dir(base: str) -> Path:
    """A local directory, or the cached snapshot of a hub id (offline, never downloads)."""
    p = Path(base)
    if p.is_dir():
        return p
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(
        base, local_files_only=True,
        # LICENSE/README may be absent from the cache; we only need the weights and configs.
        allow_patterns=["*.safetensors", "*.json"],
    ))


def target_keys_in_index(weight_map: dict[str, str], target_modules: list[str]) -> list[str]:
    """Every decoder-layer weight that LoRA should have touched."""
    wanted = {f".{t}.weight" for t in target_modules}
    return sorted(
        k for k in weight_map
        if ".layers." in k and any(k.endswith(s) for s in wanted)
    )


def check_plan(lora: dict[str, LoraPair], weight_map: dict[str, str], cfg: dict) -> list[str]:
    """Fail loudly on any LoRA/base mismatch; return the expected target keys."""
    orphans = sorted(k for k in lora if k not in weight_map)
    if orphans:
        raise ValueError(f"{len(orphans)} LoRA keys have no base key, e.g. {orphans[:3]}")
    expected = target_keys_in_index(weight_map, cfg["target_modules"])
    missing = sorted(k for k in expected if k not in lora)
    if missing:
        raise ValueError(f"{len(missing)} target modules have no LoRA weights, e.g. {missing[:3]}")
    expected_set = set(expected)
    extra = sorted(k for k in lora if k not in expected_set)
    if extra:
        raise ValueError(f"{len(extra)} LoRA modules are not in target_modules, e.g. {extra[:3]}")
    return expected


def rss_gb() -> float | None:
    if psutil is None:
        return None
    return psutil.Process().memory_info().rss / 1e9


def peak_rss_gb() -> float | None:
    if psutil is None:
        return None
    mi = psutil.Process().memory_info()
    peak = getattr(mi, "peak_wset", None)  # Windows only
    return (peak if peak is not None else mi.rss) / 1e9


def summarize(name: str, values: list[float], fmt: str = "{:.6f}") -> str:
    v = sorted(values)
    p95 = v[min(len(v) - 1, round(0.95 * (len(v) - 1)))]
    parts = [("min", v[0]), ("median", statistics.median(v)), ("p95", p95), ("max", v[-1])]
    return f"[STATS] {name}: " + " ".join(f"{k}={fmt.format(x)}" for k, x in parts)


def dtype_census(base_dir: Path, shards: list[str]) -> dict[str, int]:
    """Count stored dtypes from the safetensors headers only (no tensor data is read)."""
    counts: dict[str, int] = {}
    for s in shards:
        with safe_open(str(base_dir / s), framework="pt") as f:
            keys = list(f.keys())
            for k in keys:
                dt = str(f.get_slice(k).get_dtype())
                counts[dt] = counts.get(dt, 0) + 1
    return counts


def print_mapping_examples(lora_keys_raw: list[str], n: int = 2) -> None:
    # first and last key: different layer, different module, A and B
    for k in [lora_keys_raw[0], lora_keys_raw[-1]][:n]:
        base_key, ab = lora_key_to_base_key(k)
        print(f"[MAP] {k}  ->  {base_key}  (lora_{ab})")


def raw_adapter_keys(adapter_dir: str) -> list[str]:
    with safe_open(str(Path(adapter_dir) / "adapter_model.safetensors"), framework="pt") as f:
        return sorted(f.keys())


# ---------------------------------------------------------------------------
# Verification against the on-disk result
# ---------------------------------------------------------------------------

def verify_delta(
    w: torch.Tensor,
    wm: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    scale: float,
    x: torch.Tensor,
) -> dict:
    """Pure check of one module: does W' - W equal scale * B @ A, seen through x?

    Returns delta_err = ||d_merged - d_ref|| / ||d_ref||, the cosine of d_merged and
    d_ref, and the full-output error (info only: dominated by x @ W^T, blind to scale).
    """
    w, wm = w.float(), wm.float()
    d_merged = x @ (wm - w).T
    d_ref = scale * ((x @ a.T) @ b.T)
    y_ref = x @ w.T + d_ref
    y_merged = x @ wm.T
    delta_err = ((d_merged - d_ref).norm() / d_ref.norm()).item()
    cosine = torch.nn.functional.cosine_similarity(d_merged.flatten(), d_ref.flatten(), dim=0).item()
    full_err = ((y_merged - y_ref).norm() / y_ref.norm()).item()
    return {
        "delta_err": delta_err,
        "cosine": cosine,
        "full_err": full_err,
        "ok": delta_err < DELTA_ERR_TOLERANCE and cosine > COSINE_MIN,
    }


def verify_modules(
    n: int,
    merged_keys: list[str],
    weight_map: dict[str, str],
    base_dir: Path,
    out_dir: Path,
    lora: dict[str, LoraPair],
    scale: float,
    seed: int = 0,
) -> bool:
    """Run verify_delta on n modules spread across the layers, reading the saved files.

    Weights are read one tensor at a time with safe_open (never a whole shard). x is
    fp32 random [4, in]. A pass proves the *saved file* implements W + scale * B @ A.
    """
    keys = sorted(merged_keys)
    n = max(1, min(n, len(keys)))
    idx = sorted({round(i * (len(keys) - 1) / max(n - 1, 1)) for i in range(n)})
    gen = torch.Generator().manual_seed(seed)
    ok = True
    for i in idx:
        key = keys[i]
        shard = weight_map[key]
        with safe_open(str(base_dir / shard), framework="pt") as f:
            w = f.get_tensor(key)
        with safe_open(str(out_dir / shard), framework="pt") as f:
            wm = f.get_tensor(key)
        a, b = lora[key]
        x = torch.randn(4, w.shape[1], generator=gen)
        r = verify_delta(w, wm, a, b, scale, x)
        ok = ok and r["ok"]
        print(f"[VERIFY] {key} delta_err={r['delta_err']:.3f} cosine={r['cosine']:.4f} "
              f"full_rel_err={r['full_err']:.3e} {'ok' if r['ok'] else 'BAD'}")
    print(f"[VERIFY] {'PASS' if ok else 'FAIL'}: {len(idx)} modules, all delta_err < "
          f"{DELTA_ERR_TOLERANCE:g} and cosine > {COSINE_MIN:g}")
    return ok


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def _refuse_unsafe_out(out_dir: Path, base_dir: Path, adapter_dir: Path) -> None:
    out = out_dir.resolve()
    for name, protected in (("HF cache snapshot", base_dir), ("adapter dir", adapter_dir)):
        prot = protected.resolve()
        if out == prot or prot in out.parents or out in prot.parents:
            raise ValueError(f"--out {out} overlaps the {name} {prot}; refusing to write there")


def run(cfg: MergeConfig, n_verify: int = 0, dry_run: bool = False, verify_only: bool = False) -> bool:
    base_dir = resolve_base_dir(cfg.base_model)
    print(f"[INFO] base snapshot: {base_dir}")
    index = json.loads((base_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    weight_map: dict[str, str] = index["weight_map"]
    shards = sorted(set(weight_map.values()))

    lora, scale, acfg = load_lora(cfg.adapter_dir)
    n_layers = json.loads((base_dir / "config.json").read_text(encoding="utf-8"))["num_hidden_layers"]
    targets = acfg["target_modules"]
    print(f"[INFO] adapter: r={acfg['r']} alpha={acfg['lora_alpha']} rslora={acfg.get('use_rslora')} "
          f"dora={acfg.get('use_dora')} targets={targets}")
    print(f"[INFO] scale = {scale} ({scale_formula(acfg)})")

    raw_keys = raw_adapter_keys(cfg.adapter_dir)
    print_mapping_examples(raw_keys, 2)
    expected = check_plan(lora, weight_map, acfg)
    expected_n = n_layers * len(targets)
    plan_ok = len(expected) == expected_n == len(lora)
    print(f"[PLAN] LoRA modules={len(lora)} target modules in base={len(expected)} "
          f"expected={n_layers} layers x {len(targets)} targets = {expected_n} "
          f"{'PASS' if plan_ok else 'FAIL'}")
    if not plan_ok:
        raise ValueError("module count does not equal layers x target_modules")

    census = dtype_census(base_dir, shards)
    print(f"[INFO] stored tensor dtypes: {census}")
    total_bytes = sum((base_dir / s).stat().st_size for s in shards)
    print(f"[INFO] free RAM: {psutil.virtual_memory().available / 1e9:.1f} GB" if psutil
          else "[INFO] psutil not installed: RAM reporting skipped")

    out_dir = Path(cfg.out_dir)
    _refuse_unsafe_out(out_dir, base_dir, Path(cfg.adapter_dir))
    print(f"[PLAN] {len(shards)} shards, output ~{total_bytes / 1e9:.2f} GB -> {out_dir}")
    if dry_run:
        print("[PLAN] dry run: nothing written")
        return True
    if verify_only:
        missing = [sh for sh in shards if not (out_dir / sh).is_file()]
        if missing:
            raise FileNotFoundError(f"--verify-only: {out_dir} lacks shards {missing}")
        return verify_modules(max(n_verify, 8), sorted(lora), weight_map, base_dir, out_dir, lora, scale)

    out_dir.mkdir(parents=True, exist_ok=True)
    all_stats: list[dict] = []
    t_all = time.time()
    for i, shard in enumerate(shards, 1):
        t0 = time.time()
        tensors = load_file(str(base_dir / shard), device="cpu")
        tensors, stats = merge_shard(tensors, lora, scale, cfg.device)
        save_file(tensors, str(out_dir / shard), metadata={"format": "pt"})
        del tensors
        all_stats.extend(stats)
        rss = rss_gb()
        rss_s = f"{rss:.2f}GB" if rss is not None else "n/a"
        print(f"[MERGE] shard {i}/{len(shards)} {shard} n_target_modules={len(stats)} "
              f"seconds={time.time() - t0:.1f} rss={rss_s}")

    for fname in COPY_FILES:
        shutil.copyfile(base_dir / fname, out_dir / fname)
    for pattern in COPY_GLOBS:
        for p in sorted(base_dir.glob(pattern)):
            shutil.copyfile(p, out_dir / p.name)

    # ---- stats
    merged_keys = [s["key"] for s in all_stats]
    once = len(merged_keys) == len(set(merged_keys)) == len(lora) and set(merged_keys) == set(lora)
    print(f"[STATS] merged modules={len(all_stats)} expected={expected_n} "
          f"total_seconds={time.time() - t_all:.1f}")
    print(summarize("relative update ||delta||/||W||", [s["rel_update"] for s in all_stats]))
    print(summarize("rounding loss", [s["rounding_loss"] for s in all_stats]))
    for s in sorted(all_stats, key=lambda s: -s["rounding_loss"])[:3]:
        print(f"[STATS] worst rounding loss: {s['key']} loss={s['rounding_loss']:.4f} "
              f"rel_update={s['rel_update']:.6f}")
    print(f"[STATS] {'PASS' if once else 'FAIL'}: every LoRA module was merged exactly once")
    pk = peak_rss_gb()
    if pk is not None:
        print(f"[STATS] peak RSS={pk:.2f}GB")

    ok = once
    if n_verify > 0:
        ok = verify_modules(n_verify, merged_keys, weight_map, base_dir, out_dir, lora, scale) and ok

    size = sum(p.stat().st_size for p in out_dir.iterdir() if p.is_file())
    print(f"[DONE] output dir {out_dir} size={size / 1e9:.2f} GB")
    return ok


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Merge a LoRA adapter into bf16 base shards.")
    ap.add_argument("--base", default=DEFAULT_BASE, help="hub id (cached) or local directory")
    ap.add_argument("--adapter", default=DEFAULT_ADAPTER)
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--device", default="cpu", help="where the fp32 delta is computed")
    ap.add_argument("--verify-modules", type=int, default=0, metavar="N",
                    help="after merging, check N modules spread across layers (suggested: 8)")
    ap.add_argument("--verify-only", action="store_true",
                    help="skip the merge; verify an existing --out against base + adapter")
    ap.add_argument("--dry-run", action="store_true",
                    help="load the adapter, print mapping and plan, write nothing")
    args = ap.parse_args(argv)
    cfg = MergeConfig(args.base, args.adapter, args.out, args.device)
    ok = run(cfg, n_verify=args.verify_modules, dry_run=args.dry_run, verify_only=args.verify_only)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
