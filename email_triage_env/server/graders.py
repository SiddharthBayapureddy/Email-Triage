from __future__ import annotations

from typing import Dict

from ..models import EmailRecord, EmailState

_PRIORITY_RANK = {"low": 0, "medium": 1, "high": 2, "urgent": 3}


def _priority_credit(predicted: str | None, expected: str | None) -> float:
    if predicted is None or expected is None:
        return 0.0
    if predicted == expected:
        return 1.0
    if predicted not in _PRIORITY_RANK or expected not in _PRIORITY_RANK:
        return 0.0
    gap = abs(_PRIORITY_RANK[predicted] - _PRIORITY_RANK[expected])
    if gap == 1:
        return 0.4
    return 0.0


def _archive_expected(email: EmailRecord) -> bool:
    truth = email.ground_truth
    return bool(truth.get("spam") or truth.get("needs_reply") or truth.get("archive_after_reply", True))


def _email_score(email: EmailRecord) -> float:
    truth = email.ground_truth
    weighted_score = 0.0
    weight_total = 0.0

    category_expected = truth.get("category")
    if category_expected is not None:
        weight_total += 0.24
        weighted_score += 0.24 if email.predicted_category == category_expected else 0.0

    priority_expected = truth.get("priority")
    if priority_expected is not None:
        weight_total += 0.16
        weighted_score += 0.16 * _priority_credit(email.predicted_priority, priority_expected)

    spam_expected = truth.get("spam")
    if spam_expected is not None:
        weight_total += 0.18
        weighted_score += 0.18 if email.predicted_spam == spam_expected else 0.0

    team_expected = truth.get("escalation_team", "none")
    weight_total += 0.12
    weighted_score += 0.12 if (email.predicted_team or "none") == team_expected else 0.0

    reply_expected = truth.get("reply_template")
    if reply_expected is not None:
        weight_total += 0.12
        weighted_score += 0.12 if email.predicted_reply_template == reply_expected else 0.0
    else:
        weight_total += 0.06
        weighted_score += 0.06 if email.predicted_reply_template is None else 0.0

    weight_total += 0.08
    weighted_score += 0.08 if email.archived == _archive_expected(email) else 0.0

    workflow_credit = 0.0
    if email.opened:
        workflow_credit += 0.05
    if truth.get("needs_reply") and email.predicted_reply_template:
        workflow_credit += 0.05
    elif truth.get("spam") and email.predicted_spam is True:
        workflow_credit += 0.05
    elif not truth.get("needs_reply") and not truth.get("spam") and email.archived:
        workflow_credit += 0.05
    weight_total += 0.10
    weighted_score += workflow_credit

    penalty = 0.0
    if truth.get("spam") is False and email.predicted_spam is True:
        penalty += 0.18
    if truth.get("spam") is True and email.predicted_reply_template:
        penalty += 0.08
    if priority_expected in {"high", "urgent"} and email.predicted_priority in {"low", "medium", None}:
        penalty += 0.08
    if team_expected != "none" and (email.predicted_team or "none") == "none":
        penalty += 0.06

    if weight_total <= 0:
        return 0.0
    raw = (weighted_score / weight_total) - penalty
    return max(0.0, min(1.0, raw))


def grade_state(state: EmailState) -> Dict[str, float]:
    if not state.emails:
        return {"score": 0.0}
    email_scores = [_email_score(email) for email in state.emails]
    avg = sum(email_scores) / len(email_scores)
    coverage = sum(1 for email in state.emails if email.opened) / len(state.emails)
    final_score = (avg * 0.92) + (coverage * 0.08)
    return {"score": max(0.0, min(1.0, round(final_score, 4)))}
