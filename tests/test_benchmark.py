"""CPU-only tests for the pure helpers of src/eval/benchmark.py.

No GPU, no torch, no tensorrt_llm. What is worth pinning: the batches both backends see must be
identical (cycling), the decode-rate formula must remove prefill via T_N - T_1, the prompt hash
must be stable and sensitive, the memory-peak window logic must not leak samples from other
cells, and the report must refuse to merge runs that did not use the same prompts.
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.eval.benchmark import (
    MemoryPoller,
    check_comparable,
    cycle_batch,
    derive_metrics,
    left_pad,
    measure,
    median,
    parse_mem_line,
    peak_in_window,
    prompt_hash,
    render_report,
    token_stats,
    windows_name,
)
from src.trtllm.generate import Checker

# -- batch cycling ------------------------------------------------------------------------


def test_cycle_batch_follows_the_spec():
    items = [1, 2, 3, 4, 5, 6]
    assert cycle_batch(items, 1) == [1]
    assert cycle_batch(items, 4) == [1, 2, 3, 4]
    assert cycle_batch(items, 8) == [1, 2, 3, 4, 5, 6, 1, 2]


def test_cycle_batch_rejects_bad_input():
    with pytest.raises(ValueError):
        cycle_batch([1, 2], 0)
    with pytest.raises(ValueError):
        cycle_batch([], 3)


def test_left_pad_pads_on_the_left_and_masks():
    ids, mask = left_pad([[5, 6, 7], [8]], pad_id=0)
    assert ids == [[5, 6, 7], [0, 0, 8]]
    assert mask == [[1, 1, 1], [0, 0, 1]]


# -- metrics ------------------------------------------------------------------------------


def test_median_odd_even():
    assert median([3.0, 1.0, 2.0]) == 2.0
    assert median([1.0, 2.0, 3.0, 10.0]) == 2.5


def test_derive_metrics_formula():
    # b=4, N=128: prefill+first token 0.5 s, whole run 2.0 s.
    m = derive_metrics([0.5], [2.0], b=4, n=128)
    assert m["ttft_ms"] == pytest.approx(500.0)
    assert m["e2e_s"] == pytest.approx(2.0)
    # b*(N-1)/(T_N-T_1) = 4*127/1.5
    assert m["decode_tok_s"] == pytest.approx(4 * 127 / 1.5)
    assert m["per_seq_decode_tok_s"] == pytest.approx(127 / 1.5)
    assert m["total_tok_s"] == pytest.approx(4 * 128 / 2.0)


def test_derive_metrics_uses_medians_not_means():
    m = derive_metrics([0.5, 0.5, 9.0], [2.0, 2.0, 50.0], b=1, n=11)
    assert m["t1_median_s"] == 0.5 and m["tn_median_s"] == 2.0
    assert m["decode_tok_s"] == pytest.approx(10 / 1.5)


def test_derive_metrics_non_positive_decode_time_gives_none():
    m = derive_metrics([2.0], [2.0], b=2, n=8)
    assert m["decode_tok_s"] is None and m["per_seq_decode_tok_s"] is None
    assert m["ttft_ms"] == pytest.approx(2000.0)


def test_derive_metrics_needs_two_tokens():
    with pytest.raises(ValueError):
        derive_metrics([1.0], [1.0], b=1, n=1)


def test_token_stats():
    assert token_stats([10, 30, 20]) == {"min": 10, "median": 20.0, "max": 30}


# -- prompt hash --------------------------------------------------------------------------


def test_prompt_hash_stable_and_order_of_keys_irrelevant():
    a = {"rag": [[1, 2, 3], [4]], "short": [[5]]}
    b = {"short": [[5]], "rag": [[1, 2, 3], [4]]}
    assert prompt_hash(a) == prompt_hash(b)
    assert len(prompt_hash(a)) == 64
    # pinned to a literal: sha256 of the bytes {"x":[[1,2]]}. A change in the serialisation
    # (separators, key order) would silently invalidate stored JSONs and fail here.
    assert prompt_hash({"x": [[1, 2]]}) == (
        "9a34503c39112725210280750673dc820414c130c533fd802ee169e9c377a3d8")


def test_prompt_hash_changes_with_one_token_or_one_boundary():
    base = {"rag": [[1, 2, 3], [4]]}
    assert prompt_hash(base) != prompt_hash({"rag": [[1, 2, 4], [4]]})
    assert prompt_hash(base) != prompt_hash({"rag": [[1, 2], [3, 4]]})


# -- memory poller logic ------------------------------------------------------------------


def test_parse_mem_line():
    assert parse_mem_line("1291\n") == 1291
    assert parse_mem_line(" 2048 ") == 2048
    assert parse_mem_line("[N/A]") is None
    assert parse_mem_line("") is None


def test_peak_in_window_selects_only_the_window():
    samples = [(0.0, 1000), (1.0, 9000), (2.0, 5000), (3.0, 4000), (4.0, 12000)]
    assert peak_in_window(samples, 1.5, 3.5) == 5000
    assert peak_in_window(samples, 0.0, 4.0) == 12000


def test_peak_in_window_falls_back_to_last_sample_before_end():
    samples = [(0.0, 1000), (1.0, 7000)]
    assert peak_in_window(samples, 1.2, 1.4) == 7000
    assert peak_in_window([], 0.0, 1.0) is None
    assert peak_in_window([(5.0, 1)], 0.0, 1.0) is None


def test_memory_poller_loop_mode_with_injected_reader():
    values = iter([100, 200, 300, 400, 500, 600, 700, 800, 900, 1000] * 50)
    poller = MemoryPoller(interval_ms=1, reader=lambda: next(values), use_stream=False)
    poller.start()
    import time
    time.sleep(0.1)
    poller.stop()
    assert poller.mode == "nvidia-smi call loop"
    assert len(poller.samples) >= 3
    t_end = poller.samples[-1][0]
    assert poller.peak(0.0, t_end) >= 300


# -- measurement protocol -----------------------------------------------------------------


def test_measure_runs_warmup_then_interleaved_pairs_and_checks_lengths():
    calls = []

    def run_fn(n):
        calls.append(n)
        return (0.5 if n == 1 else 2.0), [n] * 3

    chk = Checker()
    cell = measure(run_fn, b=3, n=8, reps=2, chk=chk, name="x b=3")
    assert calls == [8, 1, 8, 1, 8]          # warm-up, then (T_1, T_N) twice
    assert chk.all_ok
    assert cell["t1_s"] == [0.5, 0.5] and cell["tn_s"] == [2.0, 2.0]
    assert cell["decode_tok_s"] == pytest.approx(3 * 7 / 1.5)


def test_measure_flags_a_run_that_stopped_early():
    def run_fn(n):
        return 1.0, [n, n - 1]               # one request ended a token early

    chk = Checker()
    measure(run_fn, b=2, n=8, reps=1, chk=chk, name="x b=2")
    assert not chk.all_ok


# -- report -------------------------------------------------------------------------------


def make_payload(sha="abc123def4567890", ttft=1000.0, tok_s=50.0, peak=9000,
                 new_tokens=128, reps=3, backend="hf_nf4", ok=True):
    def cell(scen, b):
        scale = float(b)
        return {"scenario": scen, "b": b, "ttft_ms": ttft * scale ** 0.5,
                "decode_tok_s": tok_s * scale ** 0.7, "per_seq_decode_tok_s": tok_s,
                "e2e_s": 3.0 * scale ** 0.3, "total_tok_s": 40.0 * scale, "peak_mib": peak}
    return {
        "backend": backend,
        "method": {"new_tokens": new_tokens, "reps": reps, "scenarios": ["rag", "short"],
                   "batch_sizes": [1, 4]},
        "prompt_sha256": sha,
        "prompts": {"rag": {"n": 6, "tokens": {"min": 900, "median": 1100.0, "max": 1212}},
                    "short": {"n": 6, "tokens": {"min": 60, "median": 70.0, "max": 80}}},
        "memory": {"idle_before_load_mib": 600, "after_load_mib": 6000, "load_s": 40.0},
        "environment": {"gpu": "NVIDIA GeForce RTX 5070 Ti", "driver": "591.86",
                        "os": "Windows 11", "transformers": "5.14.1", "bitsandbytes": "0.50.2",
                        "torch": "2.11.0", "model": "m", "tensorrt_llm": "1.4.0rc4",
                        "quantization": {"quant_algo": "FP8"}},
        "checks": [{"name": "c", "ok": ok, "detail": ""}],
        "results": [cell(s, b) for s in ("rag", "short") for b in (1, 4)],
    }


def test_render_report_tables_and_ratios():
    hf = make_payload(ttft=1000.0, tok_s=20.0, peak=9000)
    trt = make_payload(ttft=250.0, tok_s=60.0, peak=12000, backend="trtllm_fp8")
    md = render_report(hf, trt)
    assert "## Scenario `rag`" in md and "## Scenario `short`" in md
    # TTFT speedup is HF/TRT = 4.00x; decode speedup is TRT/HF = 3.00x at b=1
    row_b1 = next(ln for ln in md.splitlines() if ln.startswith("| 1 |"))
    assert "4.00x" in row_b1 and "3.00x" in row_b1
    assert "9000" in row_b1 and "12000" in row_b1
    assert "NF4" in md and "FP8" in md
    assert "change together" in md                 # the confound caveat is always present
    assert "NVIDIA GeForce RTX 5070 Ti" in md
    assert "between separate runs" in md           # the run-to-run noise caveat


def test_report_refuses_mismatched_prompt_hashes():
    hf = make_payload(sha="a" * 16)
    trt = make_payload(sha="b" * 16, backend="trtllm_fp8")
    assert any("prompt hashes differ" in p for p in check_comparable(hf, trt))
    with pytest.raises(ValueError, match="prompt hashes differ"):
        render_report(hf, trt)


def test_report_refuses_failed_checks_and_method_mismatch():
    hf = make_payload(ok=False)
    trt = make_payload(backend="trtllm_fp8", new_tokens=64)
    problems = check_comparable(hf, trt)
    assert any("failed checks" in p for p in problems)
    assert any("new_tokens" in p for p in problems)
    assert check_comparable(make_payload(), make_payload(backend="trtllm_fp8")) == []


# -- OS naming ----------------------------------------------------------------------------


def test_windows_name_uses_build_number():
    assert windows_name("10.0.26200") == "Windows 11 (build 26200)"
    assert windows_name("10.0.22000") == "Windows 11 (build 22000)"
    assert windows_name("10.0.19045") == "Windows 10 (build 19045)"


def test_windows_name_malformed_falls_back():
    for bad in ("", "10", "10.0", "10.0.abc", "garbage"):
        assert windows_name(bad) == "Windows"
