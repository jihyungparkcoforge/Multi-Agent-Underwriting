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
    from underwriting.enrichment.discrepancy import OperationsAgreement
    from underwriting.risk_scoring import risk_scoring_agent

    # Replace registry HTTP and the model responses; evidence selection and scoring stay real.
    async def registry(applicant: BusinessIdentity) -> EnrichmentResult:
        citation = applicant.operations[0]
        return EnrichmentResult(
            (SourceRecord("registry-ny-example-office-services", applicant),),
            agreement=OperationsAgreement(
                document_id=citation.document_id,
                page=citation.page,
                application_quote=citation.quote,
                website_id="office-services-website",
                website_quote="We provide remote administrative services.",
            ),
        )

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
        pytest.param({"observed_on": "2027-12-01"}, "record", id="future-record"),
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

    async def simulate(*, updated=False, requests=1, changed_company=False, callbacks=None):
        # Script scoring requests; on recheck the publisher may supply a corrected snapshot.
        replies: list[BaseMessage] = [AIMessage(content=json.dumps({"rework": request}))] * requests
        replies.append(AIMessage(content='{"factor_codes":["revenue"],"reason":"Verified."}'))
        model = FakeMessagesListChatModel(responses=replies)
        seen = []

        async def registry(applicant):
            if applicant.rework:
                seen.append(applicant.rework.model_dump())
                if changed_company:
                    records[0]["company_id"] = "unrelated-applicant"
                    path.write_text(json.dumps(records))
                if updated:
                    records[0]["financials"]["annual_revenue"] = str(5000000 - len(seen))
                    path.write_text(json.dumps(records))
            return await workflow_inputs["enrichment"](applicant)

        received_scores = []

        # Observe the score delivered to recommendation without calling its model.
        async def record_recommendation(facts):
            received_scores.append(facts.score)
            return Recommendation(decision="approve", reason="Reviewed", ticket_id=None)

        inputs = {
            **workflow_inputs,
            "enrichment": registry,
            "scoring": partial(risk_scoring_agent, model=model),
        }
        result = await run_recommendation_workflow(
            **inputs,
            records_path=path,
            recommendation=record_recommendation,
            config={"callbacks": callbacks or []},
            case_run=CaseRun(path=tmp_path / "db"),
        )
        return result, seen, received_scores

    return simulate, request


@pytest.mark.asyncio
async def test_rework_delivers_disputed_field_source_and_reason_to_enrichment(rework_case):
    simulate, request = rework_case

    _, seen, _ = await simulate(updated=True)

    assert seen == [request]


@pytest.mark.asyncio
async def test_rework_passes_updated_revenue_score_to_recommendation(rework_case):
    simulate, _ = rework_case

    _, _, received_scores = await simulate(updated=True)

    assert received_scores == [5]


@pytest.mark.asyncio
async def test_unchanged_disputed_evidence_opens_review_ticket(rework_case):
    simulate, _ = rework_case

    result, _, _ = await simulate()

    assert result["recommendation_result"].ticket_id is not None


@pytest.mark.asyncio
async def test_rework_stops_after_two_backward_transitions(rework_case):
    simulate, _ = rework_case

    _, seen, _ = await simulate(updated=True, requests=3)

    assert len(seen) == 2


@pytest.mark.asyncio
async def test_enrichment_service_timeout_flags_case_for_review(workflow_inputs, tmp_path):
    from underwriting.case_memory import CaseRun
    from underwriting.workflow import run_recommendation_workflow

    # Simulate an unavailable registry; incomplete identity must bypass model recommendation.
    async def unavailable(applicant):
        raise TimeoutError

    async def unexpected_recommendation(facts):
        raise AssertionError("Unverified registry identity reached model recommendation")

    result = await run_recommendation_workflow(
        **{**workflow_inputs, "enrichment": unavailable},
        recommendation=unexpected_recommendation,
        records_path=ROOT / "data/enrichment.json",
        case_run=CaseRun(path=tmp_path / "db"),
    )

    assert result["failure"] == {
        "stage": "enrichment",
        "reason": "External service error (TimeoutError)",
    }


@pytest.mark.asyncio
async def test_research_refuses_replacement_snapshot_for_another_company(rework_case):
    simulate, _ = rework_case

    result, _, _ = await simulate(changed_company=True)

    assert result["failure"] == {
        "stage": "enrichment",
        "reason": "Recheck requires evidence for the same company",
    }


@pytest.mark.asyncio
async def test_recheck_progress_names_requested_evidence(rework_case):
    from io import StringIO

    from underwriting.progress import TerminalProgress

    stream = StringIO()
    simulate, _ = rework_case

    await simulate(callbacks=[TerminalProgress(stream)])

    assert "RECHECK  Risk scoring  financials → Enrichment · Verify revenue." in stream.getvalue()


@pytest.mark.asyncio
async def test_scoring_checkpoint_surfaces_provider_timeout(workflow_inputs):
    from anthropic import APITimeoutError

    from underwriting.cli import _TimeoutModel
    from underwriting.risk_scoring import risk_scoring_agent
    from underwriting.workflow import run_scoring_workflow

    score = partial(risk_scoring_agent, model=_TimeoutModel(responses=[]))

    with pytest.raises(APITimeoutError):
        await run_scoring_workflow(
            **{**workflow_inputs, "scoring": score}, records_path=ROOT / "data/enrichment.json"
        )


@pytest.mark.asyncio
async def test_scoring_checkpoint_surfaces_evidence_recheck(workflow_inputs):
    from underwriting.rework import RecheckRequested
    from underwriting.risk_scoring import risk_scoring_agent
    from underwriting.workflow import run_scoring_workflow

    # Request an evidence recheck through the scorer's real structured response contract.
    request = {"field": "financials", "source_id": "local-mock-A", "reason": "Verify revenue."}
    model = FakeMessagesListChatModel(
        responses=[AIMessage(content=json.dumps({"rework": request}))]
    )
    score = partial(risk_scoring_agent, model=model)

    with pytest.raises(RecheckRequested, match="financials"):
        await run_scoring_workflow(
            **{**workflow_inputs, "scoring": score}, records_path=ROOT / "data/enrichment.json"
        )


@pytest.mark.asyncio
async def test_invalid_private_record_reports_missing_field(workflow_inputs, tmp_path):
    from underwriting.case_memory import CaseRun
    from underwriting.workflow import run_recommendation_workflow

    records = json.loads((ROOT / "data/enrichment.json").read_text())
    del records[0]["financials"]["annual_revenue"]
    path = tmp_path / "records.json"
    path.write_text(json.dumps(records))

    # A schema failure must refer the case without consulting the recommendation model.
    async def unexpected(facts):
        raise AssertionError("Invalid financial evidence reached recommendation")

    result = await run_recommendation_workflow(
        **workflow_inputs,
        records_path=path,
        case_run=CaseRun(path=tmp_path / "db"),
        recommendation=unexpected,
    )

    assert result["failure"] == {
        "stage": "enrichment",
        "reason": "Invalid structured result (financials.annual_revenue)",
    }


@pytest.mark.asyncio
async def test_unresolved_identity_blocks_registry_research(intake_draft, workflow_inputs):
    from underwriting.workflow import run_intake_enrichment

    intake_draft["fields"]["state"] = None
    intake_draft["issues"].append({"field": "state", "code": "ambiguous"})

    from underwriting.intake import IntakeValidationError

    with pytest.raises(IntakeValidationError, match="requires a company name and state"):
        await run_intake_enrichment(
            workflow_inputs["documents"],
            intake=workflow_inputs["intake"],
            enrichment=workflow_inputs["enrichment"],
        )


@pytest.mark.asyncio
async def test_score_from_unrelated_source_refers_case(workflow_inputs, tmp_path):
    from underwriting.case_memory import CaseRun
    from underwriting.workflow import run_recommendation_workflow

    # Return a valid score with the wrong provenance to exercise the handoff check.
    async def score(evidence, **kwargs):
        result = await workflow_inputs["scoring"](evidence, **kwargs)
        return result.model_copy(update={"source_id": "unrelated-record"})

    async def unexpected(facts):
        raise AssertionError("Unmatched evidence reached recommendation")

    result = await run_recommendation_workflow(
        **{**workflow_inputs, "scoring": score},
        records_path=ROOT / "data/enrichment.json",
        recommendation=unexpected,
        case_run=CaseRun(path=tmp_path / "db"),
    )

    assert result["failure"] == {
        "stage": "recommendation",
        "reason": "Recommendation requires scoring and activity evidence from the same record",
    }


@pytest.mark.asyncio
async def test_full_graph_reviews_matched_inspection_evidence_before_scoring(workflow_inputs):
    from underwriting.enrichment import InspectionFinding
    from underwriting.recommendation.agent import Recommendation
    from underwriting.workflow import run_recommendation_workflow

    # Stand in for policy retrieval and record exactly what reaches the scoring boundary.
    async def review(evidence):
        return InspectionFinding(
            status=evidence.status,
            citation="commercial-gl-v1#inspections",
            reason=evidence.source_id,
        )

    score = workflow_inputs.pop("scoring")
    received = []

    async def capture(evidence, **scope):
        received.append(evidence["inspection_review"])
        return await score(evidence, **scope)

    async def approve(facts):
        return Recommendation(decision="approve", reason="Reviewed case.", ticket_id=None)

    await run_recommendation_workflow(
        **workflow_inputs,
        records_path=ROOT / "data/enrichment.json",
        inspection_review=review,
        scoring=capture,
        recommendation=approve,
    )

    assert received == [
        {"status": "present", "citation": "commercial-gl-v1#inspections", "reason": "local-mock-A"}
    ]


@pytest.mark.asyncio
async def test_unidentified_row_does_not_block_verified_applicant(scoring_handoff, tmp_path):
    rows = json.loads((ROOT / "data/enrichment.json").read_text())
    path = tmp_path / "records.json"
    path.write_text(json.dumps([{}, *rows]))

    result = await scoring_handoff(records_path=path)

    assert result["risk_result"].source_id == "local-mock-A"


@pytest.mark.asyncio
async def test_matched_record_without_date_goes_to_review(workflow_inputs, tmp_path):
    from underwriting.case_memory import CaseRun
    from underwriting.recommendation import recommendation_agent
    from underwriting.workflow import run_recommendation_workflow

    rows = json.loads((ROOT / "data/enrichment.json").read_text())
    del rows[0]["observed_on"]
    path = tmp_path / "records.json"
    path.write_text(json.dumps(rows))
    case = CaseRun(path=tmp_path / "cases.sqlite3")

    result = await run_recommendation_workflow(
        **workflow_inputs,
        records_path=path,
        case_run=case,
        recommendation=partial(recommendation_agent, case_run=case),
    )

    assert result["recommendation_result"].decision == "escalate"


@pytest.mark.asyncio
async def test_permitted_low_score_with_conflicting_operations_requires_review(workflow_inputs):
    from dataclasses import replace

    from underwriting.enrichment.discrepancy import OperationsDiscrepancy
    from underwriting.recommendation import required_decision
    from underwriting.recommendation.agent import Recommendation
    from underwriting.workflow import run_recommendation_workflow

    finding = OperationsDiscrepancy(
        activity="manufacturing",
        application_affirms=False,
        document_id="application",
        page=1,
        application_quote="no manufacturing",
        website_id="company-A",
        website_quote="We manufacture parts.",
    )
    registry = workflow_inputs["enrichment"]

    async def research(applicant):
        return replace(await registry(applicant), discrepancies=(finding,))

    async def decide(facts):
        return Recommendation(
            decision=required_decision(facts), reason="Reviewed case facts.", ticket_id=None
        )

    result = await run_recommendation_workflow(
        **{**workflow_inputs, "enrichment": research},
        records_path=ROOT / "data/enrichment.json",
        recommendation=decide,
    )

    assert result["recommendation_result"].decision == "escalate"


@pytest.mark.asyncio
async def test_scoring_uses_latest_available_snapshot_with_complete_claims(
    scoring_handoff, tmp_path
):
    row = json.loads((ROOT / "data/enrichment.json").read_text())[0]
    rows = [
        {**row, "source_id": "november", "observed_on": "2026-11-30"},
        {**row, "source_id": "october", "observed_on": "2026-10-31"},
        {**row, "source_id": "future", "observed_on": "2026-12-02"},
    ]
    path = tmp_path / "records.json"
    path.write_text(json.dumps(rows))

    result = await scoring_handoff(records_path=path)

    assert result["risk_result"].source_id == "november"


@pytest.mark.asyncio
async def test_scoring_rejects_ambiguous_latest_snapshot(scoring_handoff, tmp_path):
    row = json.loads((ROOT / "data/enrichment.json").read_text())[0]
    path = tmp_path / "records.json"
    path.write_text(json.dumps([row, {**row, "source_id": "second-source"}]))

    with pytest.raises(ValueError, match="one current record"):
        await scoring_handoff(records_path=path)


@pytest.mark.asyncio
async def test_report_distinguishes_review_date_from_stale_snapshot(workflow_inputs, tmp_path):
    from datetime import date

    from underwriting.case_memory import CaseRun
    from underwriting.cli import Options, _write_report
    from underwriting.recommendation import recommendation_agent
    from underwriting.workflow import run_recommendation_workflow

    review_day = date(2026, 12, 4)
    case = CaseRun(path=tmp_path / "cases.sqlite3")
    result = await run_recommendation_workflow(
        **{**workflow_inputs, "as_of": review_day},
        records_path=ROOT / "data/enrichment.json",
        case_run=case,
        recommendation=partial(recommendation_agent, case_run=case),
    )

    _write_report(case, Options("office-services.pdf", review_day, False), result)
    report = json.loads((tmp_path / "recommendation-handoff" / f"{case.run_id}.json").read_text())

    assert (report["review_date"], report["snapshot_date"]) == ("2026-12-04", "2026-12-01")


@pytest.mark.asyncio
async def test_registry_only_research_refers_otherwise_eligible_application(
    workflow_inputs, tmp_path
):
    from dataclasses import replace

    from underwriting.case_memory import CaseRun
    from underwriting.recommendation import recommendation_agent
    from underwriting.workflow import run_recommendation_workflow

    async def registry_only(applicant):
        research = await workflow_inputs["enrichment"](applicant)
        return replace(research, agreement=None)

    model = FakeMessagesListChatModel(
        responses=[
            AIMessage(content='{"decision":"escalate","reason":"Website comparison unverified."}')
        ]
    )
    run = CaseRun(path=tmp_path / "case.sqlite")
    result = await run_recommendation_workflow(
        **{**workflow_inputs, "enrichment": registry_only},
        records_path=ROOT / "data/enrichment.json",
        recommendation=partial(recommendation_agent, model=model, case_run=run),
        case_run=run,
    )

    assert (result["failure"], result["recommendation_result"].decision) == (None, "escalate")


@pytest.mark.asyncio
async def test_expired_case_deadline_routes_to_human_review(workflow_inputs, tmp_path):
    from underwriting.case_memory import CaseRun
    from underwriting.workflow import run_recommendation_workflow

    async def unexpected(*args):
        raise AssertionError("An expired case must not reach a provider")

    result = await run_recommendation_workflow(
        **{**workflow_inputs, "intake": unexpected},
        records_path=ROOT / "data/enrichment.json",
        recommendation=unexpected,
        case_run=CaseRun(path=tmp_path / "case.sqlite"),
        deadline_seconds=0,
    )

    assert (result["failure"] or {}).get("stage") == "deadline"


@pytest.mark.asyncio
async def test_case_deadline_cancels_an_inflight_stage(workflow_inputs, tmp_path):
    import asyncio

    from underwriting.case_memory import CaseRun
    from underwriting.workflow import run_recommendation_workflow

    cancelled = asyncio.Event()

    # Hold intake open until the real graph deadline cancels it.
    async def blocked(documents):
        try:
            await asyncio.Future()
        finally:
            cancelled.set()

    async def unexpected(facts):
        raise AssertionError("An expired case must not reach recommendation")

    result = await run_recommendation_workflow(
        **{**workflow_inputs, "intake": blocked},
        records_path=ROOT / "data/enrichment.json",
        recommendation=unexpected,
        case_run=CaseRun(path=tmp_path / "case.sqlite"),
        deadline_seconds=1,
    )

    assert ((result["failure"] or {}).get("stage"), cancelled.is_set()) == ("deadline", True)
