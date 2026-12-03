import json
from io import StringIO
from pathlib import Path

from underwriting.progress import display_report

REPORT = {
    "company_name": "Example Repair Shop",
    "pdf": "example-repair-shop.pdf",
    "snapshot_date": "2026-12-01",
    "risk": {"score": 42, "reason": "Two recent claims increased the score."},
    "recommendation": {
        "decision": "escalate",
        "reason": "Score exceeds the referral threshold.",
        "ticket_id": 9,
        "ticket_uuid": "ticket-uuid",
    },
    "failure": None,
    "rechecks": [],
}
PATH = Path("artifacts/recommendation-handoff/run.json")


class _Terminal(StringIO):
    # Capture the same human-readable output an interactive Compose session receives.
    def isatty(self):
        return True


def test_interactive_report_shows_review_disposition():
    stream = _Terminal()

    display_report(REPORT, PATH, stream)

    assert "HUMAN REVIEW" in stream.getvalue()


def test_interactive_report_shows_scoring_reason():
    stream = _Terminal()

    display_report(REPORT, PATH, stream)

    assert "Two recent claims increased the score." in stream.getvalue()


def test_redirected_report_preserves_complete_json():
    stream = StringIO()

    display_report(REPORT, PATH, stream)

    assert json.loads(stream.getvalue()) == REPORT


def test_interactive_report_without_score_explains_its_absence():
    stream = _Terminal()

    display_report({**REPORT, "risk": None}, PATH, stream)

    assert "No verified score" in stream.getvalue()


def test_color_terminal_highlights_review_decision(monkeypatch):
    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.setenv("TERM", "xterm")
    stream = _Terminal()

    display_report(REPORT, PATH, stream)

    assert "\033[1;33mHUMAN REVIEW\033[0m" in stream.getvalue()


def test_terminal_report_names_disputed_source():
    request = {"field": "financials", "source_id": "ledger-A", "reason": "Verify revenue."}
    stream = _Terminal()

    display_report({**REPORT, "rechecks": [request]}, PATH, stream)

    assert "financials · ledger-A · Verify revenue." in stream.getvalue()


def test_progress_reports_stage_that_raised():
    from uuid import uuid4

    from underwriting.progress import TerminalProgress

    stream = StringIO()
    progress = TerminalProgress(stream)
    run = uuid4()
    progress.on_chain_start(
        None, {}, run_id=run, name="intake", metadata={"langgraph_node": "intake"}
    )

    progress.on_chain_error(TimeoutError(), run_id=run)

    assert stream.getvalue().splitlines()[-1] == "FAILED  Intake  TimeoutError"
