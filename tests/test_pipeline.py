"""CPU-only tests for the pure-text parts of src/rag/pipeline.py (no model loads)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.rag.pipeline import (SYSTEM_PROMPT, build_messages, code_spans,  # noqa: E402
                              groundedness)

ANSWER = (
    "Install it with:\n\n"
    "```bash\n"
    "$ sudo apt install python3-colcon-common-extensions\n"
    "colcon --help\n"
    "```\n\n"
    "Then build with `--symlink-install` to avoid re-copying files."
)


def test_code_spans_fenced_and_inline():
    spans = code_spans(ANSWER)
    assert spans == ["sudo apt install python3-colcon-common-extensions",
                     "colcon --help",
                     "--symlink-install"]


def test_code_spans_unterminated_fence_and_dedup():
    text = "```\n$ ros2 run a b\n$ ros2 run a b\nsource install/setup.bash"
    assert code_spans(text) == ["ros2 run a b", "source install/setup.bash"]


def test_code_spans_none():
    assert code_spans("No code here.") == []


def test_groundedness_counts():
    context = ("sudo apt install python3-colcon-common-extensions\n"
               "colcon build --symlink-install")
    n_in, n, flags = groundedness(ANSWER, context)
    assert (n_in, n) == (2, 3)
    assert dict(flags) == {
        "sudo apt install python3-colcon-common-extensions": True,
        "colcon --help": False,
        "--symlink-install": True,
    }


def test_groundedness_no_spans():
    assert groundedness("plain prose", "ctx") == (0, 0, [])


def test_build_messages_no_context_is_bare_question():
    q = "How do I install colcon on Ubuntu?"
    msgs = build_messages(q, None)
    assert msgs[0] == {"role": "system", "content":
                       "You are a precise assistant for ROS2 development "
                       "questions."}
    assert SYSTEM_PROMPT == msgs[0]["content"]
    assert msgs[1] == {"role": "user", "content": q}
    assert len(msgs) == 2


def test_build_messages_with_context():
    q = "How do I install colcon on Ubuntu?"
    ctx = "[1] Installing colcon\nsudo apt install python3-colcon-common-extensions"
    user = build_messages(q, ctx)[1]["content"]
    assert ctx in user
    assert user.endswith("Question: " + q)
    assert user.startswith("Answer the question using the ROS2 documentation")
