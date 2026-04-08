from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List


_ROOT = Path(__file__).resolve().parents[2]
_TASK_DIR = _ROOT / "data" / "tasks"


def load_task(task_name: str) -> Dict[str, Any]:
    task_file = _TASK_DIR / f"{task_name}.json"
    if not task_file.exists():
        raise FileNotFoundError(f"Unknown task: {task_name}")
    return json.loads(task_file.read_text(encoding="utf-8"))


def list_task_names() -> List[str]:
    return sorted(path.stem for path in _TASK_DIR.glob('*.json'))
