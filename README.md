---
title: Email Triage OpenEnv
emoji: 📧
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 8000
pinned: false
app_port: 8000
base_path: /web
tags:
  - openenv
  - email-triage
  - fastapi
  - docker
---

# Email Triage OpenEnv

A structured OpenEnv-style environment for evaluating AI agents on **email triage**.

The agent works on a simulated inbox and can:
- open emails
- classify category
- set priority
- mark spam
- escalate to a team
- select a reply template
- archive emails
- finish the task

## What this project does

This is **not** a real email client.
It is a **benchmark environment** where an agent interacts through:

- `reset()`
- `step(action)`
- `state()`

The environment returns:
- observation
- reward
- done flag
- info / final score

## Current benchmark tasks

Default benchmark tasks:
- `easy`
- `medium`
- `hard`

Additional available tasks:
- `easy_ops`
- `hard_enterprise`

## Current baseline results

Heuristic baseline (`inference.py`) latest scores:
- `easy`: **0.803**
- `medium`: **0.665**
- `hard`: **0.577**
- mean score: **0.682**

This gives a healthy difficulty curve: easy > medium > hard.

## Project structure

```text
email-triage-openenv/
├── Dockerfile
├── README.md
├── inference.py
├── openenv.yaml
├── pyproject.toml
├── server/
│   ├── __init__.py
│   └── app.py
├── data/
│   └── tasks/
│       ├── easy.json
│       ├── medium.json
│       ├── hard.json
│       ├── easy_ops.json
│       └── hard_enterprise.json
├── email_triage_env/
│   ├── __init__.py
│   ├── client.py
│   ├── models.py
│   └── server/
│       ├── app.py
│       ├── environment.py
│       ├── graders.py
│       ├── rewards.py
│       └── task_loader.py
└── tests/
    └── test_environment.py
```

## Important files

### Root
- **`inference.py`** — baseline runner; prints `[START]`, `[STEP]`, `[END]` logs.
- **`openenv.yaml`** — environment metadata, tasks, action space, endpoints, baseline info.
- **`pyproject.toml`** — dependencies, packaging, and `server` entry point.
- **`Dockerfile`** — builds the container and starts the API.

### `server/`
- **`server/app.py`** — top-level server entry point used by packaging/validator.

### `email_triage_env/`
- **`models.py`** — typed models and enums.
- **`client.py`** — Python client for calling the environment.

### `email_triage_env/server/`
- **`app.py`** — FastAPI routes and metadata endpoints.
- **`environment.py`** — core env logic for `reset`, `step`, and state transitions.
- **`graders.py`** — deterministic final scoring in `[0,1]`.
- **`rewards.py`** — dense reward shaping.
- **`task_loader.py`** — loads task fixtures from JSON.

### `data/tasks/`
Task fixtures with inbox scenarios and hidden ground truth.

## Supported actions

- `open_email`
- `classify_email`
- `set_priority`
- `mark_spam`
- `escalate`
- `draft_reply`
- `archive`
- `finish`


## API endpoints

Core endpoints:
- `GET /health`
- `POST /reset`
- `POST /step`
- `GET /state`

Required metadata endpoints:
- `GET /tasks`
- `GET /grader`
- `GET /tgrader`
- `GET /baseline`

## How evaluation works

### Dense reward
Each step gets immediate feedback.
Examples:
- correct classification → positive reward
- correct spam flag → positive reward
- invalid / harmful action → penalty

### Final score
At task completion, the grader compares the agent’s final decisions to hidden ground truth and returns a normalized score in **`[0,1]`**.

Grading emphasizes:
- category
- priority
- spam handling
- escalation correctness
- reply choice
- archive / workflow quality

## Local setup

```powershell
uv venv
.venv\Scripts\Activate.ps1
uv pip install -e ".[dev]"
```

## Run locally

```powershell
uv run uvicorn email_triage_env.server.app:app --host 127.0.0.1 --port 8000
```

## Run baseline inference

```powershell
$env:BASE_URL="http://127.0.0.1:8000"
uv run python .\inference.py
```

## Docker

Build:

```powershell
docker build -t email-triage:latest .
```

Run:

```powershell
docker run -p 8000:8000 email-triage:latest
```

## Validation

```powershell
openenv validate
```

## What to do next

1. Deploy to **Hugging Face Space**.
2. Verify remote endpoints:
   - `/health`
   - `/reset`
   - `/tasks`
   - `/grader`
   - `/baseline`
3. Re-run `inference.py` against the live Space URL.
4. Final polish only if needed: docs, task tuning, extra tests.
