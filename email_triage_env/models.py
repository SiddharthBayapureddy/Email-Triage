from __future__ import annotations

from dataclasses import asdict, dataclass, field, is_dataclass
from enum import Enum
from typing import Any, Dict, Generic, List, Optional, TypeVar


class ActionType(str, Enum):
    OPEN_EMAIL = "open_email"
    CLASSIFY_EMAIL = "classify_email"
    SET_PRIORITY = "set_priority"
    MARK_SPAM = "mark_spam"
    ESCALATE = "escalate"
    DRAFT_REPLY = "draft_reply"
    ARCHIVE = "archive"
    FINISH = "finish"


class EmailCategory(str, Enum):
    BILLING = "billing"
    ACCOUNT = "account"
    TECHNICAL = "technical"
    SHIPPING = "shipping"
    SALES = "sales"
    GENERAL = "general"
    SPAM = "spam"
    SECURITY = "security"


class PriorityLevel(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    URGENT = "urgent"


class EscalationTeam(str, Enum):
    NONE = "none"
    BILLING = "billing"
    ACCOUNT = "account"
    TECHNICAL = "technical"
    SECURITY = "security"
    SALES = "sales"
    MANAGEMENT = "management"


@dataclass
class EmailRecord:
    email_id: str
    sender: str
    subject: str
    body: str
    sender_reputation: str
    customer_tier: str
    sla_due_minutes: int
    thread_summary: str = ""
    attachment_summary: str = ""
    status: str = "pending"
    predicted_category: Optional[str] = None
    predicted_priority: Optional[str] = None
    predicted_spam: Optional[bool] = None
    predicted_team: Optional[str] = None
    predicted_reply_template: Optional[str] = None
    archived: bool = False
    opened: bool = False
    processed: bool = False
    ground_truth: Dict[str, Any] = field(default_factory=dict)


@dataclass
class EmailTriageAction:
    action_type: str
    email_id: Optional[str] = None
    category: Optional[str] = None
    priority: Optional[str] = None
    spam_flag: Optional[bool] = None
    escalation_team: Optional[str] = None
    reply_template_id: Optional[str] = None
    reason: Optional[str] = None


@dataclass
class EmailTriageObservation:
    task_name: str
    benchmark: str
    instructions: str
    inbox_snapshot: List[Dict[str, Any]]
    current_email: Optional[Dict[str, Any]]
    allowed_actions: List[str]
    step_count: int
    remaining_steps: int
    done: bool
    last_action_status: str
    last_action_error: Optional[str]
    progress_summary: Dict[str, Any]


@dataclass
class EmailState:
    episode_id: str
    task_name: str
    benchmark: str
    max_steps: int
    step_count: int = 0
    done: bool = False
    current_email_id: Optional[str] = None
    last_action_error: Optional[str] = None
    emails: List[EmailRecord] = field(default_factory=list)
    action_history: List[Dict[str, Any]] = field(default_factory=list)
    final_score: float = 0.0
    total_reward: float = 0.0


T = TypeVar("T")


@dataclass
class StepResult(Generic[T]):
    observation: T
    reward: float = 0.0
    done: bool = False
    info: Dict[str, Any] = field(default_factory=dict)


def _to_jsonable(value: Any) -> Any:
    if isinstance(value, Enum):
        return value.value
    if is_dataclass(value):
        return {k: _to_jsonable(v) for k, v in asdict(value).items()}
    if isinstance(value, dict):
        return {k: _to_jsonable(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_to_jsonable(v) for v in value]
    return value


def to_jsonable(value: Any) -> Any:
    return _to_jsonable(value)
