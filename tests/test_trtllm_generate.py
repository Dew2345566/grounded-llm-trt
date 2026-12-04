"""CPU-only tests for the pure helpers of src/trtllm/generate.py.

tensorrt_llm is not imported (it exists only in the container). What is worth pinning: the
context rebuilt from stored hits must match Retriever.build_context byte for byte (the whole
comparison with the HF answers rests on identical prompts), and the summary must count
identical answers and grounded spans the way the log lines report them.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.trtllm.generate import (
    Checker,
    find_key_question,
    hf_comparable_new_tokens,
    load_jsonl_field,
    one_line,
    rebuild_context,
    stop_ids,
    summarize,
)

TEXTS = {"a::0": "text A", "b::1": "text B\nline 2", "c::2": "text C", "d::3": "text D"}
CRUMBS = {"a::0": "Doc A > Sec", "b::1": "Doc B > Sec", "c::2": "Doc C", "d::3": "Doc D"}


def hit(rank, chunk_id, used=True):
    return {"rank": rank, "score": 0.5, "chunk_id": chunk_id, "url": "u", "used": used}


def test_rebuild_context_format_and_separator():
    ctx = rebuild_context([hit(1, "a::0"), hit(2, "b::1")], TEXTS, CRUMBS)
    assert ctx == "[1] Doc A > Sec\ntext A\n\n---\n\n[2] Doc B > Sec\ntext B\nline 2"


def test_rebuild_context_skips_unused_hits_and_keeps_rank_numbers():
    # Rank 3 was dropped by the character budget: it must not appear, and the surviving
    # blocks keep their original rank numbers.
    hits = [hit(1, "a::0"), hit(2, "b::1"), hit(3, "c::2", used=False), hit(4, "d::3")]
    ctx = rebuild_context(hits, TEXTS, CRUMBS)
    assert "text C" not in ctx
    assert ctx.split("\n\n---\n\n")[-1] == "[4] Doc D\ntext D"
    assert ctx.count("\n\n---\n\n") == 2


def test_rebuild_context_orders_by_rank_not_by_list_position():
    ctx = rebuild_context([hit(2, "b::1"), hit(1, "a::0")], TEXTS, CRUMBS)
    assert ctx.startswith("[1] Doc A > Sec")
    assert ctx.index("[1]") < ctx.index("[2]")


def test_rebuild_context_single_hit_has_no_separator_and_none_used_is_empty():
    assert rebuild_context([hit(1, "c::2")], TEXTS, CRUMBS) == "[1] Doc C\ntext C"
    assert rebuild_context([hit(1, "c::2", used=False)], TEXTS, CRUMBS) == ""


def test_rebuild_context_matches_retriever_formula():
    # Same formula as Retriever.build_context, written out independently here.
    hits = [hit(1, "a::0"), hit(2, "b::1")]
    expected = "\n\n---\n\n".join(
        f"[{h['rank']}] {CRUMBS[h['chunk_id']]}\n{TEXTS[h['chunk_id']]}" for h in hits)
    assert rebuild_context(hits, TEXTS, CRUMBS) == expected


def test_load_jsonl_field(tmp_path):
    p = tmp_path / "c.jsonl"
    rows = [{"chunk_id": "x\\y.rst::0", "text": "t0", "n": 1}, {"chunk_id": "z::1", "text": "t1"}]
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\n\n", encoding="utf-8")
    assert load_jsonl_field(p, "chunk_id", "text") == {"x\\y.rst::0": "t0", "z::1": "t1"}


def test_stop_ids_dedup_and_none():
    assert stop_ids(128009, 128009) == [128009]
    assert stop_ids(128001, 128009) == [128001, 128009]
    assert stop_ids(None, 128009) == [128009]


def test_hf_comparable_new_tokens_counts_the_stop_token():
    stops = [128009]
    assert hf_comparable_new_tokens([5, 6, 128009], "stop", stops) == 3   # eot returned
    assert hf_comparable_new_tokens([5, 6], "stop", stops) == 3           # eot swallowed
    assert hf_comparable_new_tokens([5, 6, 7], "length", stops) == 3      # hit the cap


def test_find_key_question_first_match_and_count():
    qs = ["What is a topic?", "How do I install colcon on Ubuntu?", "Which Colcon flag?"]
    assert find_key_question(qs) == (1, 2)
    assert find_key_question(["nothing here"]) == (-1, 0)


def row(config, identical, new, hf_new, g=None, hf_g=None):
    return {"config": config, "identical": identical, "new_tokens": new,
            "hf_new_tokens": hf_new, "grounded": g, "hf_grounded": hf_g}


def test_summarize_identity_tokens_and_grounded():
    rows = [
        row("tuned", True, 100, 100),
        row("tuned", False, 80, 100),
        row("tuned_rag", True, 60, 60, {"in_context": 3, "spans": 4},
            {"in_context": 3, "spans": 4}),
        row("tuned_rag", False, 40, 50, {"in_context": 1, "spans": 2},
            {"in_context": 2, "spans": 2}),
    ]
    s = summarize(rows, ["tuned", "tuned_rag"])
    assert s["tuned"]["identical"] == 1 and s["tuned"]["n"] == 2
    assert s["tuned"]["mean_new_tokens_trt"] == 90 and s["tuned"]["mean_new_tokens_hf"] == 100
    assert s["tuned"]["grounded_trt"] is None and s["tuned"]["grounded_hf"] is None
    assert s["tuned_rag"]["identical"] == 1
    assert s["tuned_rag"]["grounded_trt"] == {"in_context": 4, "spans": 6}
    assert s["tuned_rag"]["grounded_hf"] == {"in_context": 5, "spans": 6}


def test_summarize_skips_configs_without_rows():
    assert summarize([row("tuned", True, 1, 1)], ["tuned", "tuned_rag"]).keys() == {"tuned"}


def test_checker_records_failures(capsys):
    chk = Checker()
    assert chk.check("a", True, "x=1") is True
    assert chk.all_ok
    assert chk.check("b", False, "x=2") is False
    assert not chk.all_ok
    out = capsys.readouterr().out
    assert "CHECK a PASS (x=1)" in out and "CHECK b FAIL (x=2)" in out


def test_one_line_truncates_and_escapes_newlines():
    assert one_line("ab\ncd", 3) == "ab\\n"
    assert "\n" not in one_line("x\ny\r\nz" * 100)
