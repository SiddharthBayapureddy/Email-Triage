from __future__ import annotations

import uuid
from typing import Dict, Optional, Set

from ..models import EmailRecord, EmailState, EmailTriageAction, EmailTriageObservation, StepResult
from .graders import grade_state
from .rewards import compute_step_reward
from .task_loader import load_task


class EmailTriageEnvironment:
    def __init__(self) -> None:
        self._state: Optional[EmailState] = None
        self._rewarded_events: Set[str] = set()
        self._benchmark = "email_triage_openenv"

    def reset(self, task_name: str = "easy") -> StepResult[EmailTriageObservation]:
        raw_task = load_task(task_name)
        emails = [EmailRecord(**email) for email in raw_task["emails"]]
        self._state = EmailState(
            episode_id=str(uuid.uuid4()),
            task_name=task_name,
            benchmark=self._benchmark,
            max_steps=raw_task.get("max_steps", 28),
            emails=emails,
        )
        self._rewarded_events.clear()
        return StepResult(
            observation=self._build_observation("ready"),
            reward=0.0,
            done=False,
            info={"task_name": task_name},
        )

    @property
    def state(self) -> EmailState:
        if self._state is None:
            raise RuntimeError("Environment not initialized. Call reset() first.")
        return self._state

    def step(self, action: EmailTriageAction) -> StepResult[EmailTriageObservation]:
        try:
            return self._step_impl(action)
        except Exception as exc:  # noqa: BLE001
            state = self.state
            state.last_action_error = f"internal_step_error: {exc}"
            observation = self._build_observation("invalid", state.last_action_error)
            return StepResult(observation=observation, reward=-0.1, done=state.done, info={"internal_error": str(exc)})

    def _step_impl(self, action: EmailTriageAction) -> StepResult[EmailTriageObservation]:
        state = self.state
        if state.done:
            return StepResult(
                observation=self._build_observation("episode_finished", "Episode already done."),
                reward=0.0,
                done=True,
                info={"final_score": state.final_score},
            )

        state.step_count += 1
        state.last_action_error = None
        invalid = False
        reward = 0.0
        info: Dict[str, object] = {}
        email = self._get_email(action.email_id) if action.email_id else None
        action_type = action.action_type
        status = "ok"

        if action_type == "open_email":
            if email is None:
                invalid = True
                state.last_action_error = "email_id required for open_email"
                status = "invalid"
            else:
                first_open = not email.opened
                email.opened = True
                state.current_email_id = email.email_id
                reward = 0.03 if first_open else -0.02

        elif action_type == "classify_email":
            if email is None or not action.category:
                invalid = True
                state.last_action_error = "email_id and category required for classify_email"
                status = "invalid"
            elif not email.opened:
                invalid = True
                state.last_action_error = "open the email before classifying it"
                status = "invalid"
            else:
                email.predicted_category = action.category
                email.processed = True
                truth = email.ground_truth.get("category")
                reward = compute_step_reward(state, email, f"{email.email_id}:category", "category", action.category == truth, invalid, self._rewarded_events, action_value=action.category)

        elif action_type == "set_priority":
            if email is None or not action.priority:
                invalid = True
                state.last_action_error = "email_id and priority required for set_priority"
                status = "invalid"
            elif not email.opened:
                invalid = True
                state.last_action_error = "open the email before setting priority"
                status = "invalid"
            else:
                email.predicted_priority = action.priority
                truth = email.ground_truth.get("priority")
                reward = compute_step_reward(state, email, f"{email.email_id}:priority", "priority", action.priority == truth, invalid, self._rewarded_events, action_value=action.priority)

        elif action_type == "mark_spam":
            if email is None or action.spam_flag is None:
                invalid = True
                state.last_action_error = "email_id and spam_flag required for mark_spam"
                status = "invalid"
            else:
                email.predicted_spam = action.spam_flag
                truth = email.ground_truth.get("spam")
                reward = compute_step_reward(state, email, f"{email.email_id}:spam", "spam", action.spam_flag == truth, invalid, self._rewarded_events, action_value=action.spam_flag)

        elif action_type == "escalate":
            if email is None or not action.escalation_team:
                invalid = True
                state.last_action_error = "email_id and escalation_team required for escalate"
                status = "invalid"
            elif not email.opened:
                invalid = True
                state.last_action_error = "open the email before escalating it"
                status = "invalid"
            else:
                email.predicted_team = action.escalation_team
                truth = email.ground_truth.get("escalation_team", "none")
                reward = compute_step_reward(state, email, f"{email.email_id}:escalate", "escalate", action.escalation_team == truth, invalid, self._rewarded_events, action_value=action.escalation_team)

        elif action_type == "draft_reply":
            if email is None or not action.reply_template_id:
                invalid = True
                state.last_action_error = "email_id and reply_template_id required for draft_reply"
                status = "invalid"
            elif not email.opened:
                invalid = True
                state.last_action_error = "open the email before drafting a reply"
                status = "invalid"
            else:
                email.predicted_reply_template = action.reply_template_id
                truth = email.ground_truth.get("reply_template")
                reward = compute_step_reward(state, email, f"{email.email_id}:reply", "reply", action.reply_template_id == truth, invalid, self._rewarded_events, action_value=action.reply_template_id)

        elif action_type == "archive":
            if email is None:
                invalid = True
                state.last_action_error = "email_id required for archive"
                status = "invalid"
            elif not email.opened:
                invalid = True
                state.last_action_error = "open the email before archiving it"
                status = "invalid"
            else:
                email.archived = True
                expected_archive = bool(email.ground_truth.get("spam") or email.ground_truth.get("archive_after_reply", True))
                reward = compute_step_reward(state, email, f"{email.email_id}:archive", "archive", expected_archive is True, invalid, self._rewarded_events, action_value=True)

        elif action_type == "finish":
            state.done = True
            grade = grade_state(state)
            state.final_score = grade["score"]
            reward = compute_step_reward(state, None, None, None, True, invalid, self._rewarded_events, finishing=True)
            info["final_score"] = state.final_score
            status = "finished"

        else:
            invalid = True
            state.last_action_error = f"Unknown action_type: {action_type}"
            status = "invalid"

        if invalid and reward == 0.0:
            reward = compute_step_reward(state, email, None, None, False, True, self._rewarded_events)

        if state.step_count >= state.max_steps and not state.done:
            state.done = True
            grade = grade_state(state)
            state.final_score = grade["score"]
            info["final_score"] = state.final_score

        state.total_reward += reward
        state.action_history.append({
            "step": state.step_count,
            "action": action.__dict__,
            "reward": reward,
            "done": state.done,
            "error": state.last_action_error,
        })

        observation = self._build_observation(status, state.last_action_error)
        return StepResult(observation=observation, reward=reward, done=state.done, info=info)

    def _build_observation(self, status: str, error: str | None = None) -> EmailTriageObservation:
        state = self.state
        current_email = None
        if state.current_email_id:
            current = self._get_email(state.current_email_id)
            if current:
                current_email = self._visible_email(current, full_body=True)

        processed_count = sum(
            1
            for email in state.emails
            if email.predicted_category
            or email.predicted_priority
            or email.predicted_spam is not None
            or email.predicted_team
            or email.predicted_reply_template
            or email.archived
        )

        return EmailTriageObservation(
            task_name=state.task_name,
            benchmark=state.benchmark,
            instructions="Triage the inbox using structured actions. Open an email before classification, prioritization, escalation, reply drafting, or archiving.",
            inbox_snapshot=[self._visible_email(email, full_body=False) for email in state.emails],
            current_email=current_email,
            allowed_actions=["open_email", "classify_email", "set_priority", "mark_spam", "escalate", "draft_reply", "archive", "finish"],
            step_count=state.step_count,
            remaining_steps=max(0, state.max_steps - state.step_count),
            done=state.done,
            last_action_status=status,
            last_action_error=error,
            progress_summary={
                "processed_emails": processed_count,
                "total_emails": len(state.emails),
                "opened_emails": sum(1 for email in state.emails if email.opened),
                "final_score": state.final_score,
                "total_reward": round(state.total_reward, 4),
            },
        )

    def _visible_email(self, email: EmailRecord, full_body: bool) -> Dict[str, object]:
        payload = {
            "email_id": email.email_id,
            "sender": email.sender,
            "subject": email.subject,
            "sender_reputation": email.sender_reputation,
            "customer_tier": email.customer_tier,
            "sla_due_minutes": email.sla_due_minutes,
            "thread_summary": email.thread_summary,
            "attachment_summary": email.attachment_summary,
            "status": email.status,
            "opened": email.opened,
            "archived": email.archived,
            "predicted_category": email.predicted_category,
            "predicted_priority": email.predicted_priority,
            "predicted_spam": email.predicted_spam,
            "predicted_team": email.predicted_team,
            "predicted_reply_template": email.predicted_reply_template,
        }
        if full_body:
            payload["body"] = email.body
        return payload

    def _get_email(self, email_id: str | None) -> Optional[EmailRecord]:
        if email_id is None:
            return None
        for email in self.state.emails:
            if email.email_id == email_id:
                return email
        return None
