from email_triage_env.models import EmailTriageAction
from email_triage_env.server.environment import EmailTriageEnvironment


def test_reset_and_step():
    env = EmailTriageEnvironment()
    result = env.reset("easy")
    assert result.observation.task_name == "easy"
    first_id = result.observation.inbox_snapshot[0]["email_id"]

    result = env.step(EmailTriageAction(action_type="open_email", email_id=first_id))
    assert result.observation.current_email is not None
    assert result.observation.current_email["email_id"] == first_id


def test_finish_sets_score():
    env = EmailTriageEnvironment()
    env.reset("easy")
    result = env.step(EmailTriageAction(action_type="finish"))
    assert result.done is True
    assert 0.0 <= result.info["final_score"] <= 1.0
