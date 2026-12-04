"""Staged underwriting workflows from PDF intake through evidence-backed risk scoring."""

import asyncio
import logging
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import replace
from datetime import date
from pathlib import Path
from typing import Protocol, TypedDict

from anthropic import APIConnectionError, APIStatusError, APITimeoutError
from httpx import HTTPError
from langchain.agents.middleware.model_call_limit import ModelCallLimitExceededError
from langchain_core.runnables import RunnableConfig
from langchain_google_genai._common import GoogleGenerativeAIError
from langchain_google_genai.chat_models import ChatGoogleGenerativeAIError, GoogleAPIError
from langgraph.graph import END, START, StateGraph
from pydantic import ValidationError

from underwriting.case_memory import CaseRun
from underwriting.enrichment import (
    BusinessIdentity,
    EnrichmentResult,
    InspectionEvidence,
    InspectionFinding,
)
from underwriting.enrichment.records import VerifiedEnrichment, attach_scoring_evidence
from underwriting.intake import IntakeValidationError
from underwriting.intake.pdf import PdfDocument
from underwriting.intake.validation import PdfIntakeResult
from underwriting.providers.settings import timeout_seconds
from underwriting.recommendation.agent import (
    DecisionFacts,
    Recommendation,
    classify_activity,
    refer_failure,
)
from underwriting.rework import EvidenceRecheck, RecheckRequested
from underwriting.risk_scoring import RiskResult


class _Submission(TypedDict):
    documents: Sequence[PdfDocument]


class HandoffResult(TypedDict):
    intake_result: PdfIntakeResult
    enrichment_result: EnrichmentResult


class ScoringResult(TypedDict):
    intake_result: PdfIntakeResult
    enrichment_result: VerifiedEnrichment
    risk_result: RiskResult


class StageFailure(TypedDict):
    stage: str
    reason: str


class RecommendationResult(TypedDict):
    intake_result: PdfIntakeResult | None
    enrichment_result: VerifiedEnrichment | None
    risk_result: RiskResult | None
    recommendation_result: Recommendation
    failure: StageFailure | None
    rechecks: list[EvidenceRecheck]


class _RegistryState(_Submission, HandoffResult):
    pass


class _CaseState(_Submission, ScoringResult):
    recommendation_result: Recommendation
    failure: StageFailure
    pending_recheck: EvidenceRecheck | None
    rechecks: list[EvidenceRecheck]


Intake = Callable[[Sequence[PdfDocument]], Awaitable[PdfIntakeResult]]
InspectionReview = Callable[[InspectionEvidence], Awaitable[InspectionFinding]]
Enrich = Callable[[BusinessIdentity], Awaitable[EnrichmentResult]]


class Score(Protocol):
    def __call__(
        self, evidence: dict, *, company_id: str, as_of: date
    ) -> Awaitable[RiskResult]: ...


def _stage(name: str, action, full: bool, deadline: float | None = None):
    # Checkpoints expose errors directly. Full runs route failed cases to human review.
    if not full:
        return action

    async def guarded(state: _CaseState) -> dict:
        loop = asyncio.get_running_loop()
        expired = StageFailure(stage="deadline", reason="Overall underwriting deadline reached")
        if deadline is not None and loop.time() >= deadline:
            return {"failure": expired}
        timer = asyncio.timeout_at(deadline)
        try:
            async with timer:
                result = await action(state)
            if deadline is not None and loop.time() >= deadline:
                return {"failure": expired}
            return result
        except ValidationError as error:
            fields = ", ".join(".".join(map(str, e["loc"])) for e in error.errors())
            reason = f"Invalid structured result ({fields or 'document'})"
        except ValueError as error:
            reason = str(error)
        except (
            APIConnectionError,
            APIStatusError,
            HTTPError,
            GoogleGenerativeAIError,
            ModelCallLimitExceededError,
            ChatGoogleGenerativeAIError,
            GoogleAPIError,
            ConnectionError,
            TimeoutError,
        ) as error:
            if timer.expired():
                return {"failure": expired}
            reason = f"External service error ({type(error).__name__})"
        return {"failure": StageFailure(stage=name, reason=reason)}

    return guarded


def _connect(graph: StateGraph, source: str, target: str, full: bool) -> None:
    if full:
        graph.add_conditional_edges(
            source,
            lambda state: "review" if state.get("failure") else "next",
            {"review": "human_review", "next": target},
        )
    else:
        graph.add_edge(source, target)


def _applicant(result: PdfIntakeResult, request: EvidenceRecheck | None = None) -> BusinessIdentity:
    company, jurisdiction = result.fields["company_name"], result.fields["state"]
    if not isinstance(company, str) or not isinstance(jurisdiction, str):
        raise IntakeValidationError("Registry research requires a company name and state")
    operations = tuple(e for e in result.evidence if e.field == "company_description")
    return BusinessIdentity(company, jurisdiction, operations, request)


def _connect_handoff(
    graph: StateGraph, intake: Intake, research, *, full: bool, deadline: float | None = None
) -> None:
    async def extract(state: _Submission) -> dict:
        return {"intake_result": await intake(state["documents"])}

    graph.add_node("intake", _stage("intake", extract, full, deadline))
    graph.add_node("enrichment", _stage("enrichment", research, full, deadline))
    graph.add_edge(START, "intake")
    _connect(graph, "intake", "enrichment", full)


async def run_intake_enrichment(
    documents: Sequence[PdfDocument],
    *,
    intake: Intake,
    enrichment: Enrich,
    config: RunnableConfig | None = None,
) -> HandoffResult:
    async def research(state: _RegistryState) -> dict:
        applicant = _applicant(state["intake_result"])
        return {"enrichment_result": await enrichment(applicant)}

    graph = StateGraph(_RegistryState, input_schema=_Submission, output_schema=HandoffResult)
    _connect_handoff(graph, intake, research, full=False)
    graph.add_edge("enrichment", END)

    workflow = graph.compile(name="intake_enrichment")
    result = await workflow.ainvoke({"documents": documents}, config=config)
    return HandoffResult(
        intake_result=result["intake_result"], enrichment_result=result["enrichment_result"]
    )


def _scoring_graph(
    intake: Intake,
    enrichment: Enrich,
    scoring: Score,
    records_path: Path,
    as_of: date,
    output: type[ScoringResult] | type[RecommendationResult],
    retry_sleep: Callable[[float], Awaitable[None]] | None = None,
    inspection_review: InspectionReview | None = None,
    deadline: float | None = None,
):
    async def research(state: _CaseState) -> dict:
        request = state.get("pending_recheck")
        applicant = _applicant(state["intake_result"], request)
        registry = await enrichment(applicant)
        refreshed = attach_scoring_evidence(applicant, registry, records_path, as_of)

        # Re-enter scoring only if the requested evidence changed for the same company.
        if request:
            previous = state["enrichment_result"].risk_evidence
            current = refreshed.risk_evidence
            if current.company_id != previous.company_id:
                raise ValueError("Recheck requires evidence for the same company")
            if getattr(current, request.field) == getattr(previous, request.field):
                raise ValueError(
                    f"Unresolved {request.field} from {request.source_id}: {request.reason}"
                )

            # A targeted evidence recheck does not resolve a previously cited operations conflict.
            findings = list(state["enrichment_result"].discrepancies)
            findings.extend(f for f in refreshed.discrepancies if f not in findings)
            refreshed = replace(refreshed, discrepancies=tuple(findings))

        if inspection_review is not None:
            evidence = refreshed.risk_evidence
            finding = await inspection_review(
                InspectionEvidence(
                    source_id=evidence.source_id,
                    status=evidence.safety_controls.inspection_and_work_records,
                )
            )
            refreshed = replace(refreshed, inspection_review=finding)

        return {"enrichment_result": refreshed, "pending_recheck": None}

    async def assess(state: _CaseState) -> dict:
        evidence = state["enrichment_result"].risk_evidence
        payload = evidence.model_dump(mode="json")
        if finding := state["enrichment_result"].inspection_review:
            payload["inspection_review"] = finding.model_dump()

        delays = (1, 2)
        attempt = 1
        while True:
            try:
                risk = await scoring(payload, company_id=evidence.company_id, as_of=as_of)
                return {"risk_result": risk}
            except RecheckRequested as error:
                if not full:
                    raise
                history = state.get("rechecks", [])
                if len(history) >= 2:
                    raise ValueError(f"Evidence recheck limit reached. {error}") from error
                return {"pending_recheck": error.request, "rechecks": [*history, error.request]}
            except (APIConnectionError, TimeoutError, ConnectionError) as error:
                if retry_sleep is None:
                    raise
                cause = (
                    "timeout"
                    if isinstance(error, (APITimeoutError, TimeoutError))
                    else "connection failure"
                )
                if attempt > len(delays):
                    reason = (
                        f"Risk scoring {cause} after {attempt} attempts; human review required."
                    )
                    logging.getLogger(__name__).warning(reason)
                    return {"failure": StageFailure(stage="scoring", reason=reason)}

                delay = delays[attempt - 1]
                logging.getLogger(__name__).warning(
                    "Risk scoring %s on attempt %d; retrying in %d s.", cause, attempt, delay
                )
                await retry_sleep(delay)
                attempt += 1

    graph = StateGraph(_CaseState, input_schema=_Submission, output_schema=output)
    full = output is RecommendationResult
    _connect_handoff(graph, intake, research, full=full, deadline=deadline)
    graph.add_node("risk_scoring", _stage("scoring", assess, full, deadline))
    _connect(graph, "enrichment", "risk_scoring", full)
    return graph


async def run_scoring_workflow(
    documents: Sequence[PdfDocument],
    *,
    intake: Intake,
    enrichment: Enrich,
    scoring: Score,
    records_path: Path,
    as_of: date,
    config: RunnableConfig | None = None,
) -> ScoringResult:
    graph = _scoring_graph(intake, enrichment, scoring, records_path, as_of, ScoringResult)
    graph.add_edge("risk_scoring", END)
    workflow = graph.compile(name="intake_enrichment_scoring")
    result = await workflow.ainvoke({"documents": documents}, config=config)
    return ScoringResult(
        intake_result=result["intake_result"],
        enrichment_result=result["enrichment_result"],
        risk_result=result["risk_result"],
    )


async def run_recommendation_workflow(
    documents: Sequence[PdfDocument],
    *,
    intake: Intake,
    enrichment: Enrich,
    scoring: Score,
    recommendation: Callable[[DecisionFacts], Awaitable[Recommendation]],
    records_path: Path,
    as_of: date,
    case_run: CaseRun | None = None,
    inspection_review: InspectionReview | None = None,
    retry_sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    config: RunnableConfig | None = None,
    deadline_seconds: float | None = None,
) -> RecommendationResult:
    def verified_facts(state: _CaseState) -> DecisionFacts | None:
        enrichment = state.get("enrichment_result")
        evidence = enrichment.risk_evidence if enrichment else None
        risk = state.get("risk_result")
        if evidence is None or risk is None or evidence.source_id != risk.source_id:
            return None
        return DecisionFacts(
            score=state["risk_result"].score,
            activity=classify_activity(evidence.activity_codes),
            activity_source=evidence.source_id if evidence.activity_codes else None,
            issues=(
                *(
                    ("Website operations comparison is unverified",)
                    if enrichment.operations_status == "unverified"
                    else ()
                ),
                *(f"{issue.field}: {issue.code}" for issue in state["intake_result"].issues),
                *(
                    f"Conflicting operations ({finding.activity}): "
                    f"{finding.document_id} p.{finding.page} vs {finding.website_id}"
                    for finding in enrichment.discrepancies
                ),
            ),
        )

    async def recommend(state: _CaseState) -> dict:
        facts = verified_facts(state)
        if facts is None:
            raise ValueError(
                "Recommendation requires scoring and activity evidence from the same record"
            )
        return {"recommendation_result": await recommendation(facts)}

    def human_review(state: _CaseState) -> dict:
        failure = state["failure"]
        facts = verified_facts(state)
        reason = f"{failure['stage']}: {failure['reason']}"
        return {"recommendation_result": refer_failure(case_run or CaseRun(), reason, facts)}

    budget = timeout_seconds("case") if deadline_seconds is None else deadline_seconds
    deadline = asyncio.get_running_loop().time() + budget
    graph = _scoring_graph(
        intake,
        enrichment,
        scoring,
        records_path,
        as_of,
        RecommendationResult,
        retry_sleep,
        inspection_review,
        deadline,
    )
    graph.add_node("recommendation", _stage("recommendation", recommend, True, deadline))
    graph.add_node("human_review", human_review)

    def after_scoring(state: _CaseState) -> str:
        if state.get("failure"):
            return "human_review"
        if state.get("pending_recheck"):
            return "enrichment"
        return "recommendation"

    graph.add_conditional_edges(
        "risk_scoring", after_scoring, ["enrichment", "recommendation", "human_review"]
    )
    _connect(graph, "recommendation", END, True)
    graph.add_edge("human_review", END)

    result = await graph.compile(name="underwriting_pipeline").ainvoke(
        {"documents": documents}, config=config
    )
    return RecommendationResult(
        intake_result=result.get("intake_result"),
        enrichment_result=result.get("enrichment_result"),
        risk_result=result.get("risk_result"),
        recommendation_result=result["recommendation_result"],
        failure=result.get("failure"),
        rechecks=result.get("rechecks", []),
    )
