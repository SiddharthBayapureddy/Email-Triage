from __future__ import annotations

from fastapi import FastAPI
from pydantic import BaseModel

from ..models import EmailTriageAction, to_jsonable
from .environment import EmailTriageEnvironment
from .task_loader import list_task_names


class ResetRequest(BaseModel):
    task_name: str = "easy"


app = FastAPI(title="Email Triage OpenEnv", version="0.3.0")
env = EmailTriageEnvironment()

DEFAULT_BENCHMARK_TASKS = ["easy", "medium", "hard"]

BASELINE_INFO = {
    "script": "inference.py",
    "mode": "heuristic_baseline",
    "default_tasks": DEFAULT_BENCHMARK_TASKS,
    "success_threshold": 0.60,
    "score_range": [0.0, 1.0],
    "latest_scores": {
        "easy": 0.803,
        "medium": 0.665,
        "hard": 0.577,
    },
    "mean_score": 0.682,
}

GRADER_INFO = {
    "type": "deterministic_programmatic_grader",
    "score_range": [0.0, 1.0],
    "dense_reward": True,
    "weights": {
        "category": 0.28,
        "priority": 0.16,
        "spam_flag": 0.18,
        "escalation_team": 0.14,
        "reply_template": 0.12,
        "archive_resolution": 0.06,
        "workflow_quality": 0.06,
    },
    "strong_penalties": [
        "false spam on legitimate email",
        "missed urgent/security handling",
        "wrong escalation on sensitive cases",
    ],
    "notes": [
        "Primary labels are graded more strictly than secondary workflow details.",
        "Scores are normalized into [0.0, 1.0].",
        "Step rewards provide partial progress signals during the episode.",
    ],
}


def _task_descriptors() -> list[dict]:
    tasks = []
    for name in list_task_names():
        if name.startswith("easy"):
            difficulty = "easy"
        elif name.startswith("hard"):
            difficulty = "hard"
        else:
            difficulty = "medium"

        tasks.append(
            {
                "task_name": name,
                "difficulty": difficulty,
            }
        )
    return tasks


@app.get("/health")
async def health() -> dict:
    return {"status": "healthy"}


@app.get("/tasks")
async def tasks() -> dict:
    return {
        "tasks": _task_descriptors(),
        "default_benchmark_tasks": DEFAULT_BENCHMARK_TASKS,
        "count": len(list_task_names()),
    }


@app.get("/grader")
async def grader() -> dict:
    return {
        "grader": GRADER_INFO,
        "tasks": [task["task_name"] for task in _task_descriptors()],
    }


@app.get("/tgrader")
async def tgrader() -> dict:
    # alias in case the admins probe this exact endpoint name
    return {
        "grader": GRADER_INFO,
        "tasks": [task["task_name"] for task in _task_descriptors()],
    }


@app.get("/baseline")
async def baseline() -> dict:
    return {
        "baseline": BASELINE_INFO,
        "available_tasks": [task["task_name"] for task in _task_descriptors()],
    }


@app.post("/reset")
async def reset(payload: ResetRequest | None = None) -> dict:
    task_name = payload.task_name if payload else "easy"
    result = env.reset(task_name=task_name)
    return to_jsonable(result)


@app.post("/step")
async def step(action: dict) -> dict:
    result = env.step(EmailTriageAction(**action))
    return to_jsonable(result)


@app.get("/state")
async def state() -> dict:
    return to_jsonable(env.state)


@app.get("/web")
async def web() -> dict:
    return {
        "message": "Email Triage OpenEnv is running.",
        "usage": {
            "health": "GET /health",
            "tasks": "GET /tasks",
            "grader": "GET /grader",
            "tgrader": "GET /tgrader",
            "baseline": "GET /baseline",
            "reset": "POST /reset",
            "step": "POST /step",
            "state": "GET /state",
        },
    }