import json
import re
from functools import partial
from pathlib import Path

import pytest
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage, BaseMessage

from underwriting.enrichment import BusinessIdentity, EnrichmentResult
from underwriting.intake import pdf_intake_agent
from underwriting.intake.pdf import PdfDocument

ROOT = Path(__file__).resolve().parents[1]


class _IntakeModel(FakeMessagesListChatModel):
    # Script Gemini's response while the intake agent validates evidence against the real PDF.
    def bind_tools(self, tools, **kwargs):
        return self


@pytest.fixture
def intake_draft(request):
    draft = json.loads((ROOT / "evaluation/office-services-intake.json").read_text())
    if getattr(request, "param", None) == "missing-lob":
        draft["fields"]["lob"] = None
        draft["evidence"] = [e for e in draft["evidence"] if e["field"] != "lob"]
        draft["issues"] = [{"field": "lob", "code": "missing"}]
    return draft


@pytest.fixture
def intake(intake_draft):
    draft = intake_draft
    model = _IntakeModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[{"name": "validate_extraction", "args": draft, "id": "extract"}],
            ),
            AIMessage(content="Done"),
        ]
    )
    return partial(pdf_intake_agent, model=model)


@pytest.mark.asyncio
async def test_workflow_passes_validated_applicant_identity_to_enrichment(intake):
    from underwriting.workflow import run_intake_enrichment

    document = PdfDocument("application", (ROOT / "data/pdf/office-services.pdf").read_bytes())
    received: list[BusinessIdentity] = []

    # Observe the enrichment input at the stage boundary without contacting a search service.
    async def record_applicant(applicant: BusinessIdentity) -> EnrichmentResult:
        received.append(applicant)
        return EnrichmentResult(registry_records=())

    await run_intake_enrichment([document], intake=intake, enrichment=record_applicant)

    assert received == [BusinessIdentity("Example Office Services", "New York")]


@pytest.fixture
def workflow_inputs(intake):
    from datetime import date

    from underwriting.enrichment import SourceRecord
    from underwriting.risk_scoring import risk_scoring_agent

    # Replace registry HTTP and the model responses; evidence selection and scoring stay real.
    async def registry(applicant: BusinessIdentity) -> EnrichmentResult:
        return EnrichmentResult((SourceRecord("registry-ny-example-office-services", applicant),))

    model = FakeMessagesListChatModel(
        responses=[AIMessage(content='{"factor_codes":[],"reason":"No positive factors."}')]
    )
    document = PdfDocument("application", (ROOT / "data/pdf/office-services.pdf").read_bytes())
    return dict(
        documents=[document],
        intake=intake,
        enrichment=registry,
        scoring=partial(risk_scoring_agent, model=model),
        as_of=date(2026, 12, 1),
    )


@pytest.fixture
def scoring_handoff(workflow_inputs):
    from underwriting.workflow import run_scoring_workflow

    return partial(run_scoring_workflow, **workflow_inputs)


@pytest.mark.asyncio
async def test_scoring_receives_current_record_for_registered_company(scoring_handoff):
    result = await scoring_handoff(records_path=ROOT / "data/enrichment.json")

    assert result["risk_result"].source_id == "local-mock-A"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("change", "error"),
    [
        pytest.param({"history": None}, "history", id="missing-claim-ledger"),
        pytest.param({"observed_on": "2025-12-01"}, "current record", id="stale-record"),
        pytest.param(
            {"registry_source_id": "other-registry"}, "current record", id="other-business"
        ),
    ],
)
async def test_scoring_handoff_rejects_unusable_source(scoring_handoff, tmp_path, change, error):
    rows = json.loads((ROOT / "data/enrichment.json").read_text())
    rows[0].update(change)
    path = tmp_path / "records.json"
    path.write_text(json.dumps(rows))

    with pytest.raises(ValueError, match=error):
        await scoring_handoff(records_path=path)


@pytest.fixture
def recommendation_inputs(workflow_inputs):
    from underwriting.recommendation import DecisionFacts
    from underwriting.recommendation.agent import Recommendation

    received: list[DecisionFacts] = []

    # Capture the actual handoff. Recommendation model quality is checked in the standalone run.
    async def capture(facts: DecisionFacts) -> Recommendation:
        received.append(facts)
        return Recommendation(decision="approve", reason="Recorded handoff.", ticket_id=None)

    async def run():
        from underwriting.workflow import run_recommendation_workflow

        await run_recommendation_workflow(
            **workflow_inputs, records_path=ROOT / "data/enrichment.json", recommendation=capture
        )
        (facts,) = received
        return facts

    return run


@pytest.mark.asyncio
async def test_recommendation_receives_verified_scoring_and_activity_facts(recommendation_inputs):
    from underwriting.recommendation import DecisionFacts

    facts = await recommendation_inputs()

    assert facts == DecisionFacts(
        score=0, activity="permitted", activity_source="local-mock-A", issues=()
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("intake_draft", ["missing-lob"], indirect=True, ids=["missing-lob"])
async def test_recommendation_receives_unresolved_coverage_issue(recommendation_inputs):
    facts = await recommendation_inputs()

    assert any("lob" in issue.lower() for issue in facts.issues)


# ---------- case F: scoring provider timeouts ----------
class _TimeoutChat(FakeMessagesListChatModel):
    # Raise Foundry's SDK exception at the model boundary. Policy checks and graph nodes stay real.
    failures_before_success: int | None
    attempts: int = 0

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        from anthropic import APITimeoutError
        from httpx2 import Request

        self.attempts += 1
        if self.failures_before_success is None or self.attempts <= self.failures_before_success:
            raise APITimeoutError(request=Request("POST", "https://foundry.test/messages"))
        return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)


@pytest.fixture
def timeout_case(workflow_inputs, tmp_path):
    from unittest.mock import AsyncMock

    from underwriting.case_memory import CaseRun
    from underwriting.recommendation import DecisionFacts, required_decision
    from underwriting.recommendation.agent import Recommendation
    from underwriting.risk_scoring import risk_scoring_agent
    from underwriting.workflow import run_recommendation_workflow

    # Stand in for the normal recommendation stage after a successful scoring retry.
    async def recommend(facts: DecisionFacts):
        return Recommendation(
            decision=required_decision(facts),
            reason="; ".join(facts.issues) or "Complete case.",
            ticket_id=None,
        )

    case_run = CaseRun("case-F", "timeout-test", tmp_path / "tickets.sqlite")

    async def run(failures_before_success: int | None):
        model = _TimeoutChat(
            failures_before_success=failures_before_success,
            responses=[AIMessage(content='{"factor_codes":[],"reason":"No positive factors."}')],
        )
        stages = {**workflow_inputs, "scoring": partial(risk_scoring_agent, model=model)}
        result = await run_recommendation_workflow(
            **stages,
            records_path=ROOT / "data/enrichment.json",
            recommendation=recommend,
            case_run=case_run,
            retry_sleep=AsyncMock(),
        )
        return result, model.attempts

    return run


@pytest.mark.asyncio
async def test_workflow_recovers_after_first_scoring_timeout(timeout_case):
    result, _ = await timeout_case(failures_before_success=1)

    assert result["recommendation_result"].decision == "approve"


@pytest.mark.asyncio
async def test_workflow_stops_after_three_scoring_timeouts(timeout_case):
    _, attempts = await timeout_case(failures_before_success=None)

    assert attempts == 3


@pytest.mark.asyncio
async def test_workflow_escalates_exhausted_scoring_timeout(timeout_case):
    result, _ = await timeout_case(failures_before_success=None)

    assert result["recommendation_result"].decision == "escalate"


@pytest.mark.asyncio
async def test_workflow_exhausted_scoring_timeout_has_no_accepted_score(timeout_case):
    result, _ = await timeout_case(failures_before_success=None)

    assert result["risk_result"] is None


@pytest.mark.asyncio
async def test_workflow_explains_scoring_timeout_in_review_reason(timeout_case):
    result, _ = await timeout_case(failures_before_success=None)

    reason = result["recommendation_result"].reason.lower()
    assert re.search(r"(?=.*scoring)(?=.*(?:timeout|timed out))", reason, re.DOTALL)


@pytest.mark.asyncio
async def test_workflow_persists_open_ticket_after_scoring_timeout(timeout_case, tmp_path):
    import sqlite3
    from contextlib import closing

    result, _ = await timeout_case(failures_before_success=None)

    with closing(sqlite3.connect(tmp_path / "tickets.sqlite")) as db:
        row = db.execute(
            "SELECT case_id, run_id, status FROM review_tickets WHERE id = ?",
            (result["recommendation_result"].ticket_id,),
        ).fetchone()
    assert row == ("case-F", "timeout-test", "open")


@pytest.mark.asyncio
@pytest.mark.parametrize("stage", ["intake", "enrichment", "scoring", "recommendation"], ids=str)
async def test_full_workflow_records_review_for_invalid_stage_output(
    workflow_inputs, tmp_path, stage
):
    from underwriting.case_memory import CaseRun
    from underwriting.workflow import run_recommendation_workflow

    # Fail only the selected stage so earlier nodes exercise the real handoff.
    async def invalid(*args, **kwargs):
        raise ValueError("Invalid evidence")

    params = {**workflow_inputs, "recommendation": invalid, stage: invalid}
    result = await run_recommendation_workflow(
        **params,
        records_path=ROOT / "data/enrichment.json",
        case_run=CaseRun(path=tmp_path / "db"),
    )

    assert (result["failure"] or {}).get("stage") == stage


@pytest.mark.asyncio
async def test_missing_snapshot_writes_final_report_with_existing_review_ticket(
    workflow_inputs, tmp_path
):
    from datetime import date

    from underwriting.case_memory import CaseRun
    from underwriting.cli import Options, _write_report
    from underwriting.workflow import run_recommendation_workflow

    # A missing snapshot should bypass model recommendation and create the referral in Python.
    async def unused_model(facts):
        raise AssertionError("A missing snapshot requires direct human referral")

    day = date(2026, 12, 2)
    case = CaseRun(path=tmp_path / "cases.sqlite3")
    options = Options("office-services.pdf", day, False)
    result = await run_recommendation_workflow(
        **{**workflow_inputs, "as_of": day},
        records_path=ROOT / "data/enrichment.json",
        recommendation=unused_model,
        case_run=case,
    )

    _write_report(case, options, result)

    report = json.loads((tmp_path / "recommendation-handoff" / f"{case.run_id}.json").read_text())
    with case.connection() as db:
        ticket = db.execute(
            "SELECT uuid FROM ticket_keys WHERE ticket_id=?",
            (report["recommendation"]["ticket_id"],),
        ).fetchone()
    assert ticket == (report["recommendation"]["ticket_uuid"],)


@pytest.mark.asyncio
async def test_terminal_progress_shows_completed_stages_in_order(workflow_inputs, tmp_path):
    from io import StringIO

    from underwriting.case_memory import CaseRun
    from underwriting.progress import TerminalProgress
    from underwriting.recommendation.agent import Recommendation
    from underwriting.workflow import run_recommendation_workflow

    # Supply a known decision while exercising the real graph and its callback events.
    async def approve(facts):
        return Recommendation(decision="approve", reason="Verified evidence", ticket_id=None)

    stream = StringIO()
    await run_recommendation_workflow(
        **workflow_inputs,
        records_path=ROOT / "data/enrichment.json",
        recommendation=approve,
        case_run=CaseRun(path=tmp_path / "db"),
        config={"callbacks": [TerminalProgress(stream)]},
    )

    assert [
        line.split("  ")[1] for line in stream.getvalue().splitlines() if line.startswith("DONE")
    ] == [
        "Intake",
        "Enrichment",
        "Risk scoring",
        "Recommendation",
    ]


@pytest.fixture
def rework_case(workflow_inputs, tmp_path):
    from underwriting.case_memory import CaseRun
    from underwriting.recommendation.agent import Recommendation
    from underwriting.risk_scoring import risk_scoring_agent
    from underwriting.workflow import run_recommendation_workflow

    records = json.loads((ROOT / "data/enrichment.json").read_text())
    path = tmp_path / "records.json"
    path.write_text(json.dumps(records))
    request = {"field": "financials", "source_id": "local-mock-A", "reason": "Verify revenue."}

    async def simulate(*, updated=False, requests=1):
        # Script scoring requests; on recheck the publisher may supply a corrected snapshot.
        replies: list[BaseMessage] = [AIMessage(content=json.dumps({"rework": request}))] * requests
        replies.append(AIMessage(content='{"factor_codes":["revenue"],"reason":"Verified."}'))
        model = FakeMessagesListChatModel(responses=replies)
        seen = []

        async def registry(applicant):
            if applicant.rework:
                seen.append(applicant.rework.model_dump())
                if updated:
                    records[0]["financials"]["annual_revenue"] = str(5000000 - len(seen))
                    path.write_text(json.dumps(records))
            return await workflow_inputs["enrichment"](applicant)

        async def approve(facts):
            return Recommendation(decision="approve", reason="Reviewed", ticket_id=None)

        inputs = {
            **workflow_inputs,
            "enrichment": registry,
            "scoring": partial(risk_scoring_agent, model=model),
        }
        result = await run_recommendation_workflow(
            **inputs,
            records_path=path,
            recommendation=approve,
            case_run=CaseRun(path=tmp_path / "db"),
        )
        return result, seen

    return simulate, request


@pytest.mark.asyncio
async def test_rework_delivers_disputed_field_source_and_reason_to_enrichment(rework_case):
    simulate, request = rework_case
    _, seen = await simulate(updated=True)
    assert seen == [request]


@pytest.mark.asyncio
async def test_rework_scores_refreshed_record_before_recommendation(rework_case):
    simulate, _ = rework_case
    result, _ = await simulate(updated=True)
    assert result["recommendation_result"].decision == "approve"


@pytest.mark.asyncio
async def test_unchanged_disputed_evidence_opens_review_ticket(rework_case):
    simulate, _ = rework_case
    result, _ = await simulate()
    assert result["recommendation_result"].ticket_id is not None


@pytest.mark.asyncio
async def test_rework_stops_after_two_backward_transitions(rework_case):
    simulate, _ = rework_case
    _, seen = await simulate(updated=True, requests=3)
    assert len(seen) == 2
