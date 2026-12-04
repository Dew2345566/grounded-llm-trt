"""CPU-only tests for the shard-wise LoRA merge, on tiny synthetic tensors.

No real model is touched. The things worth pinning down are the merge formula, the
bit-identical pass-through of untouched tensors, the rounding-loss statistic (the
number that says whether bf16 can hold the update), and the PEFT key mapping.
"""

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.training.merge_adapter import (
    check_adapter_config,
    lora_key_to_base_key,
    merge_shard,
    verify_delta,
)

R = 2
SCALE = 2.0  # alpha 4 / r 2


def make_fake(seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    tensors = {
        "model.layers.0.self_attn.q_proj.weight": torch.randn(6, 8, generator=g).bfloat16(),
        "model.layers.0.mlp.up_proj.weight": torch.randn(10, 6, generator=g).bfloat16(),
        "model.layers.0.input_layernorm.weight": torch.randn(8, generator=g).bfloat16(),
        "model.embed_tokens.weight": torch.randn(12, 8, generator=g).bfloat16(),
    }
    lora = {
        "model.layers.0.self_attn.q_proj.weight": (
            torch.randn(R, 8, generator=g), torch.randn(6, R, generator=g)),
        "model.layers.0.mlp.up_proj.weight": (
            torch.randn(R, 6, generator=g), torch.randn(10, R, generator=g)),
    }
    return tensors, lora


def test_merge_matches_formula_within_bf16_tolerance():
    tensors, lora = make_fake()
    originals = {k: v.clone() for k, v in tensors.items()}
    merged, stats = merge_shard(tensors, lora, SCALE)
    assert len(stats) == 2
    for key, (a, b) in lora.items():
        expected = originals[key].float() + SCALE * (b @ a)
        assert merged[key].dtype == torch.bfloat16
        # one bf16 rounding: relative error at most 2^-8 of the value (plus tiny abs slack)
        assert torch.allclose(merged[key].float(), expected, rtol=2 ** -8, atol=1e-6)


def test_non_target_tensors_are_bit_identical():
    tensors, lora = make_fake()
    originals = {k: v.clone() for k, v in tensors.items()}
    merged, _ = merge_shard(tensors, lora, SCALE)
    for key in ("model.layers.0.input_layernorm.weight", "model.embed_tokens.weight"):
        assert torch.equal(merged[key], originals[key])
    assert not torch.equal(merged["model.layers.0.self_attn.q_proj.weight"],
                           originals["model.layers.0.self_attn.q_proj.weight"])


def test_rounding_loss_is_zero_when_weights_are_zero():
    key = "model.layers.0.self_attn.q_proj.weight"
    g = torch.Generator().manual_seed(1)
    a, b = torch.randn(R, 8, generator=g), torch.randn(6, R, generator=g)
    tensors = {key: torch.zeros(6, 8, dtype=torch.bfloat16)}
    _, stats = merge_shard(tensors, {key: (a, b)}, SCALE)
    # bf16 still rounds the delta itself (about 2^-9 relative), but nothing is *lost*
    assert stats[0]["rounding_loss"] < 0.01


def test_rounding_loss_is_one_when_delta_is_below_the_ulp():
    key = "model.layers.0.self_attn.q_proj.weight"
    # bf16 spacing near 1000 is 4; a 1e-4 update cannot move the weight at all
    a = torch.full((R, 8), 0.01)
    b = torch.full((6, R), 0.01)
    w = torch.full((6, 8), 1000.0, dtype=torch.bfloat16)
    tensors = {key: w.clone()}
    merged, stats = merge_shard(tensors, {key: (a, b)}, 1.0)
    assert torch.equal(merged[key], w)
    assert stats[0]["rounding_loss"] == pytest.approx(1.0, abs=1e-6)
    assert stats[0]["rel_update"] < 1e-6


def test_shape_mismatch_fails_loudly():
    key = "model.layers.0.self_attn.q_proj.weight"
    tensors = {key: torch.zeros(6, 8, dtype=torch.bfloat16)}
    bad = {key: (torch.zeros(R, 7), torch.zeros(6, R))}
    with pytest.raises(ValueError):
        merge_shard(tensors, bad, SCALE)


def test_key_mapping_strips_peft_prefix():
    k = "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight"
    assert lora_key_to_base_key(k) == ("model.layers.0.self_attn.q_proj.weight", "A")
    k = "base_model.model.model.layers.31.mlp.down_proj.lora_B.weight"
    assert lora_key_to_base_key(k) == ("model.layers.31.mlp.down_proj.weight", "B")
    # adapter name segment (PEFT in-memory form) is tolerated
    k = "base_model.model.model.layers.1.mlp.up_proj.lora_A.default.weight"
    assert lora_key_to_base_key(k) == ("model.layers.1.mlp.up_proj.weight", "A")
    with pytest.raises(ValueError):
        lora_key_to_base_key("model.layers.0.self_attn.q_proj.weight")


def test_scale_formula_and_unsupported_configs():
    base = {"r": 16, "lora_alpha": 32, "bias": "none"}
    assert check_adapter_config(base) == 2.0
    assert check_adapter_config({**base, "use_rslora": True}) == pytest.approx(32 / 4)
    with pytest.raises(ValueError):
        check_adapter_config({**base, "use_dora": True})
    with pytest.raises(ValueError):
        check_adapter_config({**base, "fan_in_fan_out": True})


def test_import_does_not_need_cuda(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    import importlib

    import src.training.merge_adapter as m
    importlib.reload(m)
    assert m.MergeConfig().device == "cpu"


def _verify_setup(scale_merge: float, scale_verify: float):
    """A weight whose update is ~1% of ||W|| (like the real adapter), merged then verified."""
    key = "model.layers.0.mlp.up_proj.weight"
    g = torch.Generator().manual_seed(7)
    w = torch.randn(64, 128, generator=g).bfloat16()
    a = torch.randn(R, 128, generator=g)
    b = torch.randn(64, R, generator=g)
    # rescale B so that ||scale_merge * B @ A|| / ||W|| is 1%
    raw = scale_merge * (b @ a)
    b = b * (0.01 * w.float().norm() / raw.norm())
    merged, _ = merge_shard({key: w.clone()}, {key: (a, b)}, scale_merge)
    x = torch.randn(4, 128, generator=g)
    return verify_delta(w, merged[key], a, b, scale_verify, x)


def test_verify_passes_for_a_correct_merge():
    r = _verify_setup(scale_merge=2.0, scale_verify=2.0)
    assert r["ok"], r
    assert r["delta_err"] < 0.4 and r["cosine"] > 0.9


def test_verify_detects_a_wrong_scale():
    # mutation test: merged with scale 2, verified against scale 1 (delta twice too big).
    # The full-output error stays tiny (the blind spot of the old metric); delta_err must not.
    r = _verify_setup(scale_merge=2.0, scale_verify=1.0)
    assert r["full_err"] < 1e-2
    assert not r["ok"], r
    assert r["delta_err"] > 0.5


def test_verify_detects_a_scale_that_is_too_large():
    # the other direction: merged with scale 2, verified against scale 4 (delta half too small).
    # delta_err is only ~0.5 here, so this is the case that needs the 0.4 threshold's margin.
    r = _verify_setup(scale_merge=2.0, scale_verify=4.0)
    assert r["full_err"] < 1e-2
    assert not r["ok"], r
    assert r["delta_err"] > 0.4


def test_verify_detects_a_wrong_module_delta():
    key = "model.layers.0.mlp.up_proj.weight"
    g = torch.Generator().manual_seed(3)
    w = torch.randn(64, 128, generator=g).bfloat16()
    a, b = torch.randn(R, 128, generator=g), torch.randn(64, R, generator=g)
    a2, b2 = torch.randn(R, 128, generator=g), torch.randn(64, R, generator=g)
    merged, _ = merge_shard({key: w.clone()}, {key: (a2, b2)}, SCALE)  # someone else's delta
    r = verify_delta(w, merged[key], a, b, SCALE, torch.randn(4, 128, generator=g))
    assert not r["ok"], r
