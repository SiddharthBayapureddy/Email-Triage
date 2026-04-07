from __future__ import annotations

from typing import Dict

from ..models import EmailRecord, EmailState


def _email_score(email: EmailRecord) -> float:
    truth = email.ground_truth
    score = 0.0
    weight_total = 0.0

    checks = [
        (0.30, email.predicted_category, truth.get("category")),
        (0.20, email.predicted_priority, truth.get("priority")),
        (0.20, email.predicted_spam, truth.get("spam")),
        (0.10, email.predicted_team or "none", truth.get("escalation_team", "none")),
        (0.10, email.predicted_reply_template, truth.get("reply_template")),
    ]

    for weight, predicted, expected in checks:
        if expected is None:
            continue
        weight_total += weight
        if predicted == expected:
            score += weight

    weight_total += 0.10
    status_ok = False
    if truth.get("spam") is True:
        status_ok = bool(email.archived or email.predicted_spam)
    elif truth.get("needs_reply"):
        status_ok = bool(email.predicted_reply_template)
    else:
        status_ok = bool(email.archived)
    if status_ok:
        score += 0.10

    if weight_total <= 0:
        return 0.0
    return max(0.0, min(1.0, score / weight_total))


def grade_state(state: EmailState) -> Dict[str, float]:
    if not state.emails:
        return {"score": 0.0}
    email_scores = [_email_score(email) for email in state.emails]
    final_score = sum(email_scores) / len(email_scores)
    return {"score": max(0.0, min(1.0, round(final_score, 4)))}
