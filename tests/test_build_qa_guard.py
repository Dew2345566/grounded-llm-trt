"""
Tests for the consecutive-failure guard in data/build_qa.py.

Regression target: the old stop rule was `n_failed > 20 and n_failed > n_called`,
which compared TOTAL failures with successes. After ~400 good calls a quota wall
printed 412 errors before it could fire. The guard counts failures IN A ROW.

build_qa imports its provider SDKs lazily (urllib inside the call functions), so
importing it needs no API key and no network.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data.build_qa import FailureGuard


def run(guard: FailureGuard, events: list[bool]) -> int | None:
    """Feed events (True = API success, False = failure). Return the 1-based
    index of the event that told the caller to stop, or None."""
    for i, ok in enumerate(events, 1):
        if ok:
            guard.success()
        elif guard.failure():
            return i
    return None


def test_quota_wall_after_many_successes_stops_on_tenth_failure():
    # The real incident: ~400 good calls, then the daily quota ran out.
    # Old rule: n_failed > 20 and n_failed > n_called (400) -> needed 401
    # failures, so it would NOT have stopped within these 15.
    events = [True] * 400 + [False] * 15
    guard = FailureGuard(max_consecutive=10)
    assert run(guard, events) == 410
    assert guard.consecutive == 10
    assert guard.total == 10


def test_intermittent_failures_never_stop():
    guard = FailureGuard(max_consecutive=10)
    assert run(guard, [False, True] * 100) is None
    assert guard.total == 100
    assert guard.consecutive == 0


def test_counter_resets_after_a_success():
    guard = FailureGuard(max_consecutive=10)
    assert run(guard, [False] * 9 + [True] + [False] * 9) is None
    assert guard.consecutive == 9


def test_total_counts_every_failure():
    guard = FailureGuard(max_consecutive=10)
    run(guard, [False] * 3 + [True] + [False] * 4 + [True] + [False] * 2)
    assert guard.total == 9
    assert guard.consecutive == 2
