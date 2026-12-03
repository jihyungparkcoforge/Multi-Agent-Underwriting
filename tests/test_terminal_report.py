import json
from io import StringIO
from pathlib import Path

from underwriting.progress import display_report

REPORT = {
    "company_name": "Example Repair Shop",
    "pdf": "example-repair-shop.pdf",
    "snapshot_date": "2026-12-01",
    "risk": {"score": 42},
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


def test_redirected_report_preserves_complete_json():
    stream = StringIO()

    display_report(REPORT, PATH, stream)

    assert json.loads(stream.getvalue()) == REPORT


def test_interactive_report_without_score_explains_its_absence():
    stream = _Terminal()

    display_report({**REPORT, "risk": None}, PATH, stream)

    assert "No verified score" in stream.getvalue()
