import json
from pathlib import Path
from typing import Literal

import pytest
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage

from underwriting.case_memory import CaseRun
from underwriting.recommendation import DecisionFacts, recommendation_agent, required_decision


class _Reviewer(FakeMessagesListChatModel):
    # Only the model is scripted. The policy gate and SQLite ticket tool stay real.
    def bind_tools(self, tools, **kwargs):
        return self


def _review(decision, *, request_ticket=False):
    # Script the tool request separately so tests can exercise a missed or premature call.
    requests = (
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "create_ticket",
                        "args": {"reason": "Inspection needed."},
                        "id": "ticket-1",
                    }
                ],
            )
        ]
        if request_ticket
        else []
    )
    return _Reviewer(
        responses=[
            *requests,
            AIMessage(
                content=json.dumps(
                    {"decision": decision, "reason": "Reviewed the verified evidence."}
                )
            ),
        ]
    )


def _facts(score, activity: Literal["permitted", "excluded", "unknown"] = "permitted", issues=()):
    return DecisionFacts(
        score=score, activity=activity, activity_source="verified-001", issues=issues
    )


@pytest.fixture
def run(tmp_path: Path):
    return CaseRun("case-A", "run-1", tmp_path / "cases.sqlite")


@pytest.mark.parametrize(
    ("score", "activity", "issues", "expected"),
    [
        (29, "permitted", (), "approve"),
        (30, "permitted", (), "escalate"),
        (0, "excluded", (), "deny"),
        (None, "permitted", (), "escalate"),
        (0, "unknown", (), "escalate"),
        (0, "permitted", ("missing inspection",), "escalate"),
        (None, "excluded", ("incomplete ledger",), "deny"),
    ],
    ids=[
        "below-threshold",
        "at-threshold",
        "verified-exclusion",
        "missing-score",
        "unknown-activity",
        "unresolved-evidence",
        "exclusion-precedence",
    ],
)
def test_required_decision_applies_commercial_policy(score, activity, issues, expected):
    facts = _facts(score, activity, issues)

    assert required_decision(facts) == expected


@pytest.mark.asyncio
async def test_recommendation_rejects_approval_at_threshold(run):
    with pytest.raises(ValueError, match="contradicts"):
        await recommendation_agent(_facts(30), model=_review("approve"), case_run=run)


@pytest.mark.asyncio
async def test_recommendation_retry_returns_existing_human_review_ticket(run):
    first = await recommendation_agent(
        _facts(30), model=_review("escalate", request_ticket=True), case_run=run
    )

    second = await recommendation_agent(
        _facts(30), model=_review("escalate", request_ticket=True), case_run=run
    )

    assert first.ticket_id is not None and second.ticket_id == first.ticket_id


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("score", "activity", "decision"),
    [(29, "permitted", "approve"), (0, "excluded", "deny")],
    ids=["approve", "deny"],
)
async def test_recommendation_terminal_decision_leaves_no_ticket(run, score, activity, decision):
    result = await recommendation_agent(
        _facts(score, activity), model=_review(decision), case_run=run
    )

    assert result.ticket_id is None


@pytest.mark.asyncio
async def test_recommendation_rejects_unjustified_human_review_before_creating_database(run):
    from contextlib import suppress

    with suppress(ValueError):
        await recommendation_agent(
            _facts(29), model=_review("escalate", request_ticket=True), case_run=run
        )

    assert not run.path.exists()


@pytest.mark.asyncio
async def test_recommendation_create_ticket_records_requested_review_reason(run):
    model = _review("escalate", request_ticket=True)

    result = await recommendation_agent(_facts(30), model=model, case_run=run)

    with run.connection() as db:
        reason = db.execute(
            "SELECT reason FROM review_tickets WHERE id=?", (result.ticket_id,)
        ).fetchone()
    assert reason[0] == "Inspection needed."


@pytest.mark.asyncio
async def test_recommendation_escalation_without_ticket_request_fails(run):
    model = _review("escalate")

    with pytest.raises(ValueError, match="create_ticket"):
        await recommendation_agent(_facts(30), model=model, case_run=run)
