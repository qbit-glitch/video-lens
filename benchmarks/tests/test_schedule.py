"""Tests for the seeded schedule."""
from __future__ import annotations

from benchmarks.vmme.data import Question
from benchmarks.vmme.runner import ARMS
from benchmarks.vmme.schedule import make_schedule


def questions(n: int = 12) -> list[Question]:
    return [Question(f"{i:03d}-{j}", f"{i:03d}", "y", "T", "Q?", ("A. a", "B. b"), "A")
            for i in range(n) for j in (1, 2, 3)]


def test_schedule_is_deterministic_grouped_and_complete() -> None:
    qs = questions()
    a, b = make_schedule(qs, ARMS, 5), make_schedule(list(reversed(qs)), ARMS, 5)
    assert a == b and len(a) == len(qs) * len(ARMS)
    pairs = [(q.question_id, arm) for q, arm in a]
    assert len(set(pairs)) == len(pairs)
    for i in range(0, len(a), len(ARMS)):
        group = a[i:i + len(ARMS)]
        assert len({q.question_id for q, _ in group}) == 1
        assert {arm for _, arm in group} == set(ARMS)


def test_different_seeds_give_different_orders() -> None:
    qs = questions()
    first = [q.question_id for q, _ in make_schedule(qs, ARMS, 1)][::4]
    second = [q.question_id for q, _ in make_schedule(qs, ARMS, 2)][::4]
    assert first != second and sorted(first) == sorted(second)


def test_arm_order_varies_between_questions() -> None:
    schedule = make_schedule(questions(), ARMS, 3)
    orders = {tuple(arm for _, arm in schedule[i:i + 4]) for i in range(0, len(schedule), 4)}
    assert len(orders) > 1
