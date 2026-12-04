"""CPU-only tests for the pure helpers of src/trtllm/quantize.py.

Neither modelopt nor tensorrt_llm is imported (they exist only in the container). What is
worth pinning: the calibration sample is reproducible for a seed (the checkpoint must be
reproducible), and the amax summary counts the defects that would ship a broken scale
(zero, NaN, inf, never-calibrated).
"""

import json
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.trtllm.quantize import (
    build_max_memory,
    expected_quantized_linears,
    length_stats,
    sample_calibration_texts,
    summarize_amax,
)


@pytest.fixture
def chunks(tmp_path):
    p = tmp_path / "chunks.jsonl"
    rows = [{"chunk_id": f"c{i}", "text": f"chunk number {i}"} for i in range(50)]
    rows.insert(3, {"chunk_id": "empty", "text": "   "})
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\n\n", encoding="utf-8")
    return p


def test_sample_is_deterministic_for_seed(chunks):
    a = sample_calibration_texts(chunks, 10, seed=0)
    b = sample_calibration_texts(chunks, 10, seed=0)
    c = sample_calibration_texts(chunks, 10, seed=1)
    assert a == b
    assert a != c


def test_sample_respects_size_and_skips_empty(chunks):
    texts = sample_calibration_texts(chunks, 10, seed=0)
    assert len(texts) == 10
    assert len(set(texts)) == 10
    assert all(t.strip() for t in texts)
    # asking for more than exist returns every usable chunk once
    assert len(sample_calibration_texts(chunks, 1000, seed=0)) == 50


def test_summarize_amax_counts_defects():
    amaxes = [
        torch.tensor(2.0),
        torch.tensor([0.5, 0.0, 4.0]),
        torch.tensor(float("nan")),
        torch.tensor([float("inf"), 1.0]),
        None,
    ]
    s = summarize_amax(amaxes)
    assert s.n_quantizers == 5
    assert s.n_values == 7
    assert s.n_zero == 1
    assert s.n_nan == 1
    assert s.n_inf == 1
    assert s.n_missing == 1
    assert s.n_bad == 4
    # range is over finite values only: 0.0 is included, nan/inf are not
    assert s.min == 0.0
    assert s.max == 4.0


def test_summarize_amax_clean_per_tensor():
    s = summarize_amax([torch.tensor(1.0), torch.tensor(3.0), torch.tensor(2.0)])
    assert s.n_bad == 0
    assert (s.min, s.median, s.max) == (1.0, 2.0, 3.0)


def test_summarize_amax_accepts_bf16_and_empty():
    s = summarize_amax([torch.tensor([1.0, 2.0], dtype=torch.bfloat16)])
    assert s.n_bad == 0 and s.max == 2.0
    assert summarize_amax([]).n_quantizers == 0


def test_small_helpers():
    assert expected_quantized_linears(32) == 224
    assert build_max_memory(12, 18.5) == {0: "12GiB", "cpu": "18.5GiB"}
    assert length_stats([3, 1, 2]) == {"n": 3, "min": 1, "median": 2, "max": 3}
