import json
from pathlib import Path
from typing import Literal

import pytest
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage

from underwriting.case_memory import CaseRun
from underwriting.recommendation import DecisionFacts, recommendation_agent, required_decision
from underwriting.recommendation.agent import classify_activity


@pytest.mark.parametrize(
    ("codes", "expected"),
    [
        pytest.param(("repair", "retail"), "permitted", id="two-permitted"),
        pytest.param(("retail", "roofing"), "excluded", id="exclusion-takes-precedence"),
        pytest.param(("retail", "unlisted"), "unknown", id="unlisted-secondary-activity"),
        pytest.param((), "unknown", id="missing-classification"),
    ],
)
def test_classify_activity_applies_appetite_to_verified_codes(codes, expected):
    assert classify_activity(codes) == expected


def _review(decision):
    # Only Foundry's final proposal is scripted. Policy validation and ticket storage stay real.
    proposal = {"decision": decision, "reason": "Reviewed the verified evidence."}
    return FakeMessagesListChatModel(responses=[AIMessage(content=json.dumps(proposal))])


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
    first = await recommendation_agent(_facts(30), model=_review("escalate"), case_run=run)

    second = await recommendation_agent(_facts(30), model=_review("escalate"), case_run=run)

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
        await recommendation_agent(_facts(29), model=_review("escalate"), case_run=run)

    assert not run.path.exists()


@pytest.mark.asyncio
async def test_recommendation_escalation_records_validated_proposal_reason(run):
    model = _review("escalate")

    result = await recommendation_agent(_facts(30), model=model, case_run=run)

    with run.connection() as db:
        reason = db.execute(
            "SELECT reason FROM review_tickets WHERE id=?", (result.ticket_id,)
        ).fetchone()
    assert reason[0] == "Reviewed the verified evidence."


@pytest.mark.asyncio
async def test_resubmitted_case_reuses_open_ticket_across_runs(run):
    first = await recommendation_agent(_facts(30), model=_review("escalate"), case_run=run)
    replay = CaseRun(case_id=run.case_id, path=run.path)

    result = await recommendation_agent(_facts(30), model=_review("escalate"), case_run=replay)

    assert result.ticket_id == first.ticket_id


@pytest.mark.asyncio
async def test_replayed_referral_keeps_ticket_uuid(run):
    from uuid import UUID

    first = await recommendation_agent(_facts(30), model=_review("escalate"), case_run=run)
    replay = CaseRun(case_id=run.case_id, path=run.path)

    result = await recommendation_agent(_facts(30), model=_review("escalate"), case_run=replay)

    assert str(UUID(result.ticket_uuid or "")) == first.ticket_uuid


def test_ticket_keeps_each_runs_reason_once_on_replay(run):
    from underwriting.recommendation.tickets import open_ticket

    ticket_id, _ = open_ticket(run, "first facts", "intake timeout")
    later = CaseRun(run.case_id, "run-2", run.path)
    open_ticket(later, "new facts", "scoring timeout")

    open_ticket(later, "new facts", "scoring timeout")

    with run.connection() as db:
        events = db.execute(
            "SELECT run_id, facts, reason FROM ticket_events WHERE ticket_id=? ORDER BY run_id",
            (ticket_id,),
        ).fetchall()
    assert events == [
        ("run-1", "first facts", "intake timeout"),
        ("run-2", "new facts", "scoring timeout"),
    ]


def test_reusing_legacy_ticket_preserves_original_referral(run):
    from underwriting.recommendation.tickets import open_ticket

    ticket_id, _ = open_ticket(run, "original facts", "intake timeout")
    with run.connection() as db:
        # Reproduce the previous schema, which stored only the first referral on the ticket.
        db.execute("DROP TABLE ticket_events")
    replay = CaseRun(run.case_id, "run-2", run.path)

    open_ticket(replay, "new facts", "scoring timeout")

    with run.connection() as db:
        original = db.execute(
            "SELECT facts, reason FROM ticket_events WHERE ticket_id=? AND run_id=?",
            (ticket_id, run.run_id),
        ).fetchone()
    assert original == ("original facts", "intake timeout")
