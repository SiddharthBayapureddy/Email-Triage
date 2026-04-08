from email_triage_env.models import EmailTriageAction
from email_triage_env.server.environment import EmailTriageEnvironment
from email_triage_env.server.task_loader import list_task_names


def test_task_catalog_has_more_than_three_tasks() -> None:
    tasks = list_task_names()
    assert len(tasks) >= 5
    assert {"easy", "medium", "hard"}.issubset(set(tasks))


def test_reset_and_finish_score_range() -> None:
    env = EmailTriageEnvironment()
    result = env.reset("easy")
    assert result.observation.task_name == "easy"
    finish = env.step(EmailTriageAction(action_type="finish"))
    assert finish.done is True
    assert 0.0 <= finish.info["final_score"] <= 1.0


def test_open_before_classify_is_enforced() -> None:
    env = EmailTriageEnvironment()
    env.reset("easy")
    result = env.step(EmailTriageAction(action_type="classify_email", email_id="easy_1", category="billing"))
    assert result.reward < 0
    assert result.observation.last_action_error is not None
