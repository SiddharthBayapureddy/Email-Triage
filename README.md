---
title: Email Triage OpenEnv
emoji: 📧
colorFrom: blue
colorTo: indigo
sdk: docker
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

A compact OpenEnv-style environment for evaluating an AI agent on **email triage**.
The agent interacts with a simulated inbox and takes structured actions like opening emails, classifying them, assigning priority, marking spam, escalating to the right team, selecting a reply template, archiving, and finishing the episode.

## What this project does

This is **not** a real email client.
It is a **benchmark environment** with the standard loop:

- `reset()` → start a fresh task
- `step(action)` → take one structured action
- `state()` → inspect current environment state

Each episode returns:

- an **observation**
- a **reward**
- a **done** flag
- **info**, including final score at the end

## Main features

- 3 deterministic tasks: `easy`, `medium`, `hard`
- dense step rewards
- deterministic final grader with score in `[0, 1]`
- FastAPI server for the environment
- Python client for interacting with the server
- baseline `inference.py` runner
- Docker support for local and HF Space deployment

## Project structure

```text
email-triage-openenv/
├── Dockerfile
├── README.md
├── inference.py
├── openenv.yaml
├── pyproject.toml
├── data/
│   └── tasks/
│       ├── easy.json
│       ├── medium.json
│       └── hard.json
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

## Most important files

### `inference.py`
Runs the benchmark end-to-end.
It connects to the environment, runs the tasks, and prints the required structured logs:

- `[START]`
- `[STEP]`
- `[END]`

It can use:
- a running local server through `BASE_URL`
- or a Docker image through `IMAGE_NAME`
- and it can use an OpenAI-compatible model path when API credentials are present

### `email_triage_env/models.py`
Defines the core typed models and enums used across the project.
This includes action schemas, observations, email records, state objects, and supporting enums like category, priority, and action type.

### `email_triage_env/client.py`
Provides the Python client used by `inference.py`.
It sends requests to `/reset`, `/step`, and `/state`, and is the main interface between the agent runner and the environment server.

### `email_triage_env/server/app.py`
FastAPI entrypoint.
It exposes the HTTP API for the environment, including:

- `GET /health`
- `POST /reset`
- `POST /step`
- `GET /state`
- `GET /web`

### `email_triage_env/server/environment.py`
The core environment engine.
This file handles:

- episode creation in `reset()`
- action execution in `step()`
- state transitions
- done logic
- observation construction
- final task completion flow

If the project has a “main brain,” it is this file.

### `email_triage_env/server/graders.py`
Computes the final deterministic benchmark score.
It compares the agent’s final decisions against hidden task ground truth and normalizes the result into `[0, 1]`.

### `email_triage_env/server/rewards.py`
Defines dense step-level rewards and penalties.
This gives the agent feedback during the episode, instead of only at the end.

### `email_triage_env/server/task_loader.py`
Loads the JSON task files from `data/tasks/`.
This keeps the benchmark scenarios external and easy to edit.

### `data/tasks/*.json`
These are the benchmark fixtures.
They define the inbox contents, hidden ground truth, and difficulty progression.

- `easy.json` → simple, obvious inbox cases
- `medium.json` → more routing / escalation decisions
- `hard.json` → ambiguity, spam/security, and harder triage cases

### `tests/test_environment.py`
Basic smoke tests that verify the reset/step flow and scoring behavior.
This is the first check you should run before inference or Docker testing.

### `Dockerfile`
Containerizes the environment server.
It installs the package, copies task data, exposes port `8000`, and starts Uvicorn.
This is required for Docker-based execution and Hugging Face Spaces deployment.

### `openenv.yaml`
Metadata/config file for the environment.
Useful for packaging and OpenEnv-style validation/integration.

### `pyproject.toml`
Python package configuration.
Contains project metadata, dependency declarations, and build settings.

## API and runtime flow

Typical flow:

1. Agent calls `reset()`
2. Environment returns inbox observation
3. Agent sends structured actions through `step(action)`
4. Environment updates state and returns reward + next observation
5. Agent eventually sends `finish`
6. Final grader computes a normalized score

## Action space

Current supported actions:

- `open_email`
- `classify_email`
- `set_priority`
- `mark_spam`
- `escalate`
- `draft_reply`
- `archive`
- `finish`

## Task design

- **Easy**: obvious billing / account / spam cases
- **Medium**: adds escalation and reply selection
- **Hard**: more ambiguity, higher stakes, and harder routing decisions

## Local setup

### Install dependencies

```bash
uv venv
.venv\Scripts\activate
uv pip install -e ".[dev]"
```

### Run tests

```bash
uv run pytest
```

### Start the server

```bash
uv run uvicorn email_triage_env.server.app:app --host 127.0.0.1 --port 8000
```

### Quick API checks

```bash
curl http://127.0.0.1:8000/health
curl -X POST http://127.0.0.1:8000/reset
```

### Run inference

```bash
BASE_URL=http://127.0.0.1:8000
uv run python inference.py
```

## Docker

### Build image

```bash
docker build -t email-triage:latest .
```

### Run container

```bash
docker run -p 8000:8000 email-triage:latest
```

Then test:

```bash
curl http://127.0.0.1:8000/health
curl -X POST http://127.0.0.1:8000/reset
```

## Environment variables

Typical variables:

- `BASE_URL` → connect to an already-running server
- `IMAGE_NAME` → run against a Docker image
- `API_BASE_URL` → OpenAI-compatible endpoint
- `MODEL_NAME` → model identifier
- `HF_TOKEN` → API key/token

## Summary

This project is a modular, benchmark-style **email triage environment** built around:

- clean task fixtures
- a reusable server/client split
- dense rewards
- deterministic grading
- inference automation
- containerized deployment

The most important implementation files are:

- `inference.py`
- `email_triage_env/models.py`
- `email_triage_env/client.py`
- `email_triage_env/server/app.py`
- `email_triage_env/server/environment.py`
- `email_triage_env/server/graders.py`
- `email_triage_env/server/rewards.py`
- `email_triage_env/server/task_loader.py`
