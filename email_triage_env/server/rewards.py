from __future__ import annotations

from typing import Set

from ..models import EmailRecord, EmailState
from .graders import grade_state

_PRIORITY_RANK = {"low": 0, "medium": 1, "high": 2, "urgent": 3}


def _priority_reward(predicted: str | None, expected: str | None) -> float:
    if predicted is None or expected is None:
        return -0.02
    if predicted == expected:
        return 0.10
    if predicted in _PRIORITY_RANK and expected in _PRIORITY_RANK:
        if abs(_PRIORITY_RANK[predicted] - _PRIORITY_RANK[expected]) == 1:
            return 0.02
    return -0.06


def compute_step_reward(
    state: EmailState,
    email: EmailRecord | None,
    event_key: str | None,
    event_type: str | None,
    was_correct: bool,
    invalid: bool,
    already_rewarded: Set[str],
    action_value: object | None = None,
    finishing: bool = False,
) -> float:
    if invalid:
        return -0.10

    reward = 0.0
    if email and event_key and event_key not in already_rewarded:
        truth = email.ground_truth
        if event_type == "category":
            reward += 0.14 if was_correct else -0.06
        elif event_type == "priority":
            reward += _priority_reward(str(action_value) if action_value is not None else None, truth.get("priority"))
        elif event_type == "spam":
            if was_correct:
                reward += 0.15
            elif action_value is True and truth.get("spam") is False:
                reward -= 0.18
            else:
                reward -= 0.06
        elif event_type == "escalate":
            reward += 0.11 if was_correct else -0.06
        elif event_type == "reply":
            reward += 0.11 if was_correct else -0.05
        elif event_type == "archive":
            reward += 0.05 if was_correct else -0.03
        already_rewarded.add(event_key)

    if finishing:
        reward += grade_state(state)["score"] - 0.40

    return round(max(-1.0, min(1.0, reward)), 4)
