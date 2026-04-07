from __future__ import annotations

from fastapi import FastAPI
from pydantic import BaseModel

from ..models import EmailTriageAction, to_jsonable
from .environment import EmailTriageEnvironment


class ResetRequest(BaseModel):
    task_name: str = "easy"


app = FastAPI(title="Email Triage OpenEnv", version="0.1.0")
env = EmailTriageEnvironment()


@app.get("/health")
async def health() -> dict:
    return {"status": "healthy"}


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
            "reset": "POST /reset",
            "step": "POST /step",
            "state": "GET /state",
        },
    }
