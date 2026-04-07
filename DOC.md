# Email Triage OpenEnv

A real-world **OpenEnv environment** where an AI agent learns to perform **email triage** on a simulated inbox.

---

## What this project is

This project is **not** a real email app like Gmail or Outlook.

It is a **simulated inbox environment** built for the OpenEnv hackathon, where an AI agent interacts through the standard:

- `reset()`
- `step(action)`
- `state()`

The agent is given a set of emails and must decide:

- what each email is about,
- how urgent it is,
- what action should be taken next.

The environment is designed to imitate a realistic triage workflow that a human support assistant, inbox manager, or operations agent would actually perform.

---

## Project objective

Build a complete, containerized, deployable OpenEnv benchmark where an AI agent can learn and be evaluated on **email triage**.

The final system must include:

- a real-world task simulation,
- typed OpenEnv models,
- at least 3 tasks with increasing difficulty,
- deterministic graders,
- dense reward signals,
- a reproducible baseline inference script,
- Docker deployment,
- Hugging Face Space deployment,
- clear documentation.

---

## In simple terms

The AI agent will:

1. look at incoming emails,
2. inspect subject/body/metadata,
3. decide what the email category is,
4. assign priority,
5. possibly mark spam,
6. possibly escalate,
7. possibly choose a reply action,
8. finish when triage is complete.

So the project is essentially a **testbed for evaluating how well an AI can manage an inbox**.

---

## Why Email Triage is a strong domain

Email triage is a very good fit for this hackathon because it is:

- **real-world**
- **multi-step**
- **easy to simulate**
- **easy to grade deterministically**
- naturally supports **easy → medium → hard** task design
- allows **dense rewards** instead of sparse binary success

It maps well to tasks humans actually perform in operations, customer support, and productivity workflows.

---

## What the environment will simulate

The environment will present a fake but realistic inbox containing emails such as:

- urgent billing complaints
- normal support requests
- spam / phishing emails
- internal escalation requests
- VIP customer emails
- routine low-priority requests

The agent will take structured actions to triage the inbox correctly.

---

## Core interaction model

The environment follows the OpenEnv-style loop:

### `reset()`
Starts a fresh episode and returns the initial observation.

### `step(action)`
Executes one agent action and returns:

- next observation
- reward
- done flag
- metadata/info

### `state()`
Returns the full current environment state.

---

## Main agent actions

The agent may eventually support actions such as:

- `open_email`
- `classify_email`
- `set_priority`
- `mark_spam`
- `escalate`
- `draft_reply`
- `archive`
- `finish`

### Recommended v1 action set
For the first version, keep it small:

- `open_email`
- `classify_email`
- `set_priority`
- `finish`

Then expand later with spam, escalation, reply, archive.

---

## Task design

The benchmark should contain **3 tasks** with increasing difficulty.

### Task 1 — Easy
Basic categorization and prioritization.

Examples:
- support request
- billing issue
- spam
- general inquiry

Agent goal:
- open relevant emails
- classify correctly
- assign priority
- finish cleanly

---

### Task 2 — Medium
Triage plus operational decision-making.

Examples:
- customer complaint needing escalation
- account issue needing fast attention
- one ambiguous email

Agent goal:
- classify
- prioritize
- escalate if needed
- possibly choose a simple reply action

---

### Task 3 — Hard
Full inbox management with ambiguity and risk.

Examples:
- phishing disguised as urgent mail
- VIP customer with SLA
- multiple simultaneous urgent emails
- misleading subject lines
- thread context

Agent goal:
- avoid harmful mistakes
- prioritize correctly
- handle ambiguity
- maximize total inbox triage quality

---

## Reward design

The reward should be **dense**, not just final binary success.

### Good dense signals
Examples:

- correct classification → positive reward
- correct priority assignment → positive reward
- correct spam flag → positive reward
- correct escalation → positive reward
- useful inbox exploration → small positive reward
- repeated/redundant action → small penalty
- invalid action → penalty
- harmful action → large penalty

### Final score
At episode end, a deterministic grader should produce a normalized score in:

- `0.0` to `1.0`

---

## Grader design

The graders should be:

- deterministic
- reproducible
- task-specific
- bounded in `[0,1]`

Each email in a task fixture can have hidden ground-truth labels such as:

- true category
- true priority
- spam / non-spam
- correct escalation target
- correct next action

The grader compares the agent’s final decisions against this hidden ground truth.

---

## Recommended tech stack

- **Python 3.11**
- **FastAPI** — API server
- **Uvicorn** — ASGI server
- **Pydantic v2** — typed models
- **openenv-core** — OpenEnv integration / validation
- **OpenAI Python SDK** — required for `inference.py`
- **pytest** — tests
- **ruff** — linting
- **python-dotenv** — environment variable loading
- **Docker** — containerization
- **Hugging Face Docker Space** — deployment target

---

## One-line dependency install

```bash
uv add fastapi "uvicorn[standard]" pydantic "pydantic[email]" openenv-core openai pytest ruff python-dotenv



email-triage-openenv/
├── inference.py
├── openenv.yaml
├── README.md
├── pyproject.toml
├── .env.example
├── Dockerfile
├── app/
│   ├── __init__.py
│   ├── main.py
│   ├── models.py
│   ├── env.py
│   ├── tasks.py
│   ├── graders.py
│   ├── rewards.py
│   ├── actions.py
│   └── utils.py
├── data/
│   └── tasks/
│       ├── easy.json
│       ├── medium.json
│       └── hard.json
└── tests/
    ├── test_env.py
    ├── test_graders.py
    └── test_tasks.py