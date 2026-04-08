from __future__ import annotations

import asyncio
import json
import os
import textwrap
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv
from openai import OpenAI

from email_triage_env import EmailTriageAction, EmailTriageEnv
from email_triage_env.server.task_loader import list_task_names

load_dotenv()

HF_TOKEN = os.getenv("HF_TOKEN")
API_KEY = HF_TOKEN or os.getenv("OPENAI_API_KEY") or os.getenv("API_KEY")

API_BASE_URL = os.getenv("API_BASE_URL", "https://router.huggingface.co/v1")
MODEL_NAME = os.getenv("MODEL_NAME", "Qwen/Qwen2.5-72B-Instruct")

BASE_URL = os.getenv("BASE_URL")
LOCAL_IMAGE_NAME = os.getenv("LOCAL_IMAGE_NAME")

BENCHMARK = "email_triage_openenv"
TASKS = [task.strip() for task in os.getenv("TASKS", "easy,medium,hard").split(",") if task.strip()]
AVAILABLE_TASKS = list_task_names()
MAX_STEPS = int(os.getenv("MAX_STEPS", "36"))

SYSTEM_PROMPT = textwrap.dedent(
    """
    You are controlling an email triage agent.
    Reply with exactly one JSON object and nothing else.
    Allowed action types:
    - open_email
    - classify_email
    - set_priority
    - mark_spam
    - escalate
    - draft_reply
    - archive
    - finish

    Always open an email before classifying, prioritizing, escalating, replying, or archiving.
    Prefer completing triage for the currently opened email before moving on.
    """
).strip()

ALLOWED_ACTIONS = {
    "open_email",
    "classify_email",
    "set_priority",
    "mark_spam",
    "escalate",
    "draft_reply",
    "archive",
    "finish",
}


def log_start(task: str, env: str, model: str) -> None:
    print(f"[START] task={task} env={env} model={model}", flush=True)


def log_step(step: int, action: str, reward: float, done: bool, error: Optional[str]) -> None:
    error_val = error if error else "null"
    print(
        f"[STEP] step={step} action={action} reward={reward:.2f} done={str(done).lower()} error={error_val}",
        flush=True,
    )


def log_end(success: bool, steps: int, score: float, rewards: List[float]) -> None:
    rewards_str = ",".join(f"{r:.2f}" for r in rewards)
    print(f"[END] success={str(success).lower()} steps={steps} score={score:.3f} rewards={rewards_str}", flush=True)


def _heuristic_action(observation: Dict[str, Any]) -> Dict[str, Any]:
    inbox = observation["inbox_snapshot"]
    current = observation.get("current_email")

    if current is None:
        for email in inbox:
            if not email["opened"]:
                return {"action_type": "open_email", "email_id": email["email_id"]}
        return {"action_type": "finish"}

    email_id = current["email_id"]
    subject = (current.get("subject") or "").lower()
    body = (current.get("body") or "").lower()
    text = f"{subject} {body}"

    if current.get("predicted_category") is None:
        if any(token in text for token in ["invoice", "charged", "billing", "refund", "contract", "tax"]):
            category = "billing"
        elif any(token in text for token in ["password", "login", "locked out", "scim", "provisioning", "account"]):
            category = "account"
        elif any(token in text for token in ["500 error", "api", "bug", "crash", "latency", "integration", "deployment"]):
            category = "technical"
        elif any(token in text for token in ["shipment", "tracking", "delivery", "customs", "carrier", "replacement"]):
            category = "shipping"
        elif any(token in text for token in ["pricing", "quote", "procurement", "trial", "demo", "enterprise plan"]):
            category = "sales"
        elif any(token in text for token in ["phishing", "security", "spoof", "verify account immediately", "credential"]):
            category = "security"
        elif any(token in text for token in ["limited time offer", "crypto", "click here", "prize", "sweepstakes"]):
            category = "spam"
        else:
            category = "general"
        return {"action_type": "classify_email", "email_id": email_id, "category": category}

    if current.get("predicted_priority") is None:
        if current.get("sla_due_minutes", 9999) <= 25 or "urgent" in text or "sev1" in text or "asap" in text:
            priority = "urgent"
        elif current.get("sla_due_minutes", 9999) <= 90 or current.get("customer_tier") == "vip":
            priority = "high"
        elif any(token in text for token in ["minor", "when convenient", "typo", "newsletter"]):
            priority = "low"
        else:
            priority = "medium"
        return {"action_type": "set_priority", "email_id": email_id, "priority": priority}

    if current.get("predicted_spam") is None and current.get("predicted_category") in {"spam", "security"}:
        spam_like = any(token in text for token in ["click here", "prize", "verify account immediately", "crypto", "guaranteed"])
        return {"action_type": "mark_spam", "email_id": email_id, "spam_flag": spam_like}

    if current.get("predicted_team") is None:
        cat = current.get("predicted_category")
        team_map = {
            "billing": "billing",
            "account": "account",
            "technical": "technical",
            "security": "security",
            "sales": "sales",
            "shipping": "technical",
        }
        if cat in team_map:
            return {"action_type": "escalate", "email_id": email_id, "escalation_team": team_map[cat]}

    if current.get("predicted_reply_template") is None and current.get("predicted_category") != "spam":
        template_map = {
            "billing": "billing_ack",
            "account": "account_help",
            "technical": "technical_triage",
            "security": "security_escalation",
            "general": "general_ack",
            "sales": "sales_followup",
            "shipping": "shipping_update",
        }
        template = template_map.get(current.get("predicted_category"))
        if template:
            return {"action_type": "draft_reply", "email_id": email_id, "reply_template_id": template}

    if not current.get("archived"):
        return {"action_type": "archive", "email_id": email_id}

    unresolved = [
        email for email in inbox
        if not email["opened"] or email["predicted_category"] is None or email["predicted_priority"] is None
    ]
    if unresolved:
        return {"action_type": "open_email", "email_id": unresolved[0]["email_id"]}
    return {"action_type": "finish"}


def _build_prompt(step: int, observation: Dict[str, Any], history: List[Dict[str, Any]]) -> str:
    recent = history[-4:]
    return textwrap.dedent(
        f"""
        Step number: {step}
        Current observation JSON:
        {json.dumps(observation, ensure_ascii=False)}

        Recent action history JSON:
        {json.dumps(recent, ensure_ascii=False)}

        Return exactly one JSON object matching the action schema.
        """
    ).strip()


def _validate_action(data: Dict[str, Any], observation: Dict[str, Any]) -> bool:
    if not isinstance(data, dict):
        return False

    action_type = data.get("action_type")
    if action_type not in ALLOWED_ACTIONS:
        return False

    valid_ids = {email["email_id"] for email in observation.get("inbox_snapshot", [])}
    if action_type != "finish" and data.get("email_id") not in valid_ids:
        return False

    if action_type == "classify_email" and not data.get("category"):
        return False
    if action_type == "set_priority" and not data.get("priority"):
        return False
    if action_type == "mark_spam" and "spam_flag" not in data:
        return False
    if action_type == "escalate" and not data.get("escalation_team"):
        return False
    if action_type == "draft_reply" and not data.get("reply_template_id"):
        return False

    return True


def _get_model_action(
    client: Optional[OpenAI],
    step: int,
    observation: Dict[str, Any],
    history: List[Dict[str, Any]],
) -> Dict[str, Any]:
    heuristic = _heuristic_action(observation)
    if client is None:
        return heuristic

    try:
        completion = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": _build_prompt(step, observation, history)},
            ],
            temperature=0.1,
            max_tokens=180,
        )
        text = (completion.choices[0].message.content or "").strip()
        data = json.loads(text)
        if not _validate_action(data, observation):
            return heuristic
        return data
    except Exception:
        return heuristic


async def _connect_env() -> EmailTriageEnv:
    if BASE_URL:
        return EmailTriageEnv(BASE_URL)
    if LOCAL_IMAGE_NAME:
        return await EmailTriageEnv.from_docker_image(LOCAL_IMAGE_NAME)
    raise ValueError("Set BASE_URL or LOCAL_IMAGE_NAME")


async def run_task(task_name: str, client: Optional[OpenAI]) -> None:
    env = await _connect_env()
    rewards: List[float] = []
    history: List[Dict[str, Any]] = []
    steps_taken = 0
    score = 0.0
    success = False

    log_start(task=task_name, env=BENCHMARK, model=MODEL_NAME)
    try:
        result = await env.reset(task_name=task_name)

        for step in range(1, MAX_STEPS + 1):
            if result.done:
                break

            observation = result.observation.__dict__
            action_dict = _get_model_action(client, step, observation, history)
            action = EmailTriageAction(**action_dict)

            result = await env.step(action)
            rewards.append(result.reward)
            steps_taken = step

            action_str = json.dumps(action_dict, ensure_ascii=False, separators=(",", ":"))
            log_step(
                step=step,
                action=action_str,
                reward=result.reward,
                done=result.done,
                error=result.observation.last_action_error,
            )

            history.append(
                {
                    "step": step,
                    "action": action_dict,
                    "reward": result.reward,
                    "done": result.done,
                    "error": result.observation.last_action_error,
                }
            )

            if result.done:
                score = float(
                    result.info.get(
                        "final_score",
                        result.observation.progress_summary.get("final_score", 0.0),
                    )
                )
                success = score >= 0.65
                break

        if not result.done:
            finish = EmailTriageAction(action_type="finish")
            result = await env.step(finish)
            rewards.append(result.reward)
            steps_taken += 1
            log_step(
                step=steps_taken,
                action='{"action_type":"finish"}',
                reward=result.reward,
                done=result.done,
                error=result.observation.last_action_error,
            )
            score = float(
                result.info.get(
                    "final_score",
                    result.observation.progress_summary.get("final_score", 0.0),
                )
            )
            success = score >= 0.65
    finally:
        await env.close()
        log_end(success=success, steps=steps_taken, score=score, rewards=rewards)


async def main() -> None:
    client = OpenAI(base_url=API_BASE_URL, api_key=API_KEY) if API_KEY else None

    for task_name in TASKS:
        if task_name not in AVAILABLE_TASKS:
            raise ValueError(f"Unknown task '{task_name}'. Available tasks: {AVAILABLE_TASKS}")
        await run_task(task_name, client)


if __name__ == "__main__":
    asyncio.run(main())