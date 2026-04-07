from __future__ import annotations

from typing import Set

from ..models import EmailRecord, EmailState
from .graders import grade_state


def compute_step_reward(
    state: EmailState,
    email: EmailRecord | None,
    event_key: str | None,
    was_correct: bool,
    invalid: bool,
    already_rewarded: Set[str],
    finishing: bool = False,
) -> float:
    if invalid:
        return -0.08

    reward = 0.0
    if email and event_key and event_key not in already_rewarded:
        if was_correct:
            reward += 0.12
            already_rewarded.add(event_key)
        else:
            reward -= 0.04

    if finishing:
        reward += grade_state(state)["score"] - 0.5

    return round(max(-1.0, min(1.0, reward)), 4)
