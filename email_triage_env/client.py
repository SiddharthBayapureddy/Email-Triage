from __future__ import annotations

import asyncio
import socket
import subprocess
import time
from dataclasses import fields
from typing import Any, Dict, Optional

import httpx

from .models import EmailState, EmailTriageAction, EmailTriageObservation, StepResult


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


class EmailTriageEnv:
    def __init__(self, base_url: str, container_id: str | None = None) -> None:
        self.base_url = base_url.rstrip("/")
        self._client = httpx.AsyncClient(base_url=self.base_url, timeout=30.0)
        self._container_id = container_id

    async def __aenter__(self) -> "EmailTriageEnv":
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        await self.close()

    @classmethod
    async def from_docker_image(cls, image_name: str) -> "EmailTriageEnv":
        port = _find_free_port()
        proc = subprocess.run(
            ["docker", "run", "-d", "-p", f"{port}:8000", image_name],
            capture_output=True,
            text=True,
            check=True,
        )
        container_id = proc.stdout.strip()
        base_url = f"http://127.0.0.1:{port}"
        client = cls(base_url=base_url, container_id=container_id)
        await client._wait_until_ready()
        return client

    async def _wait_until_ready(self, timeout: float = 25.0) -> None:
        deadline = time.time() + timeout
        last_error: Optional[Exception] = None
        while time.time() < deadline:
            try:
                response = await self._client.get("/health")
                if response.status_code == 200:
                    return
            except Exception as exc:  # noqa: BLE001
                last_error = exc
            await asyncio.sleep(0.5)
        raise RuntimeError(f"Environment did not become ready: {last_error}")

    async def reset(self, task_name: str = "easy") -> StepResult[EmailTriageObservation]:
        response = await self._client.post("/reset", json={"task_name": task_name})
        response.raise_for_status()
        return self._parse_result(response.json())

    async def step(self, action: EmailTriageAction) -> StepResult[EmailTriageObservation]:
        response = await self._client.post("/step", json=action.__dict__)
        response.raise_for_status()
        return self._parse_result(response.json())

    async def state(self) -> EmailState:
        response = await self._client.get("/state")
        response.raise_for_status()
        return EmailState(**response.json())

    async def close(self) -> None:
        await self._client.aclose()
        if self._container_id:
            subprocess.run(["docker", "rm", "-f", self._container_id], capture_output=True, text=True)

    def _parse_result(self, payload: Dict[str, Any]) -> StepResult[EmailTriageObservation]:
        return StepResult(
            observation=EmailTriageObservation(**payload["observation"]),
            reward=float(payload.get("reward", 0.0)),
            done=bool(payload.get("done", False)),
            info=payload.get("info", {}),
        )
