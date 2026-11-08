"""The run order: questions shuffled with a recorded seed, all arms of a question together."""
from __future__ import annotations

import random
from collections.abc import Sequence

from benchmarks.vmme.data import Question
from benchmarks.vmme.runner import Arm

__all__ = ["make_schedule"]


def make_schedule(questions: Sequence[Question], arms: Sequence[Arm],
                  seed: int) -> list[tuple[Question, Arm]]:
    """Every (question, arm) pair exactly once, in a seeded, input-order-independent order.

    A question's arms are consecutive (in a seeded random order), so stopping at any point
    leaves complete paired data for all earlier questions.
    """
    rng = random.Random(seed)  # noqa: S311  (reproducible ordering, not security)
    ordered = sorted(questions, key=lambda q: q.question_id)
    rng.shuffle(ordered)
    schedule: list[tuple[Question, Arm]] = []
    for question in ordered:
        order = list(arms)
        rng.shuffle(order)
        schedule += [(question, arm) for arm in order]
    return schedule
