"""Staged underwriting workflows from PDF intake through evidence-backed risk scoring."""

import asyncio
import logging
from collections.abc import Awaitable, Callable, Sequence
from datetime import date
from pathlib import Path
from typing import Protocol, TypedDict

from anthropic import APIConnectionError, APITimeoutError
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph

from underwriting.case_memory import CaseRun
from underwriting.enrichment import BusinessIdentity, EnrichmentResult
from underwriting.enrichment.records import attach_scoring_evidence
from underwriting.intake import IntakeValidationError
from underwriting.intake.pdf import PdfDocument
from underwriting.intake.validation import PdfIntakeResult
from underwriting.recommendation.agent import (
    DecisionFacts,
    Recommendation,
    classify_activity,
    refer_scoring_failure,
)
from underwriting.risk_scoring import RiskResult


class _Submission(TypedDict):
    documents: Sequence[PdfDocument]


class HandoffResult(TypedDict):
    intake_result: PdfIntakeResult
    enrichment_result: EnrichmentResult


class ScoringResult(HandoffResult):
    risk_result: RiskResult


class RecommendationResult(HandoffResult):
    risk_result: RiskResult | None
    recommendation_result: Recommendation


class _CaseState(_Submission, RecommendationResult):
    scoring_failure: str


Intake = Callable[[Sequence[PdfDocument]], Awaitable[PdfIntakeResult]]
Enrich = Callable[[BusinessIdentity], Awaitable[EnrichmentResult]]


class Score(Protocol):
    async def __call__(self, evidence: dict, *, company_id: str, as_of: date) -> RiskResult: ...


def _handoff_graph(intake: Intake, enrichment: Enrich, output: type[HandoffResult]):
    async def extract(state: _Submission) -> dict:
        return {"intake_result": await intake(state["documents"])}

    async def research(state: _CaseState) -> dict:
        fields = state["intake_result"].fields
        company, jurisdiction = fields["company_name"], fields["state"]
        if not isinstance(company, str) or not isinstance(jurisdiction, str):
            raise IntakeValidationError("Registry research requires a company name and state")
        operations = tuple(
            e for e in state["intake_result"].evidence if e.field == "company_description"
        )
        applicant = BusinessIdentity(company, jurisdiction, operations)
        return {"enrichment_result": await enrichment(applicant)}

    graph = StateGraph(_CaseState, input_schema=_Submission, output_schema=output)
    graph.add_node("intake", extract)
    graph.add_node("enrichment", research)
    graph.add_edge(START, "intake")
    graph.add_edge("intake", "enrichment")
    return graph


async def run_intake_enrichment(
    documents: Sequence[PdfDocument],
    *,
    intake: Intake,
    enrichment: Enrich,
    config: RunnableConfig | None = None,
) -> HandoffResult:
    graph = _handoff_graph(intake, enrichment, HandoffResult)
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
    output: type[HandoffResult],
    retry_sleep: Callable[[float], Awaitable[None]] | None = None,
):
    async def research(applicant: BusinessIdentity) -> EnrichmentResult:
        registry = await enrichment(applicant)
        return attach_scoring_evidence(applicant, registry, records_path, as_of)

    async def assess(state: _CaseState) -> dict:
        evidence = state["enrichment_result"].risk_evidence
        if evidence is None:
            raise ValueError("Risk scoring requires verified evidence")
        payload = evidence.model_dump(mode="json")
        delays = (1, 2)
        attempt = 1
        while True:
            try:
                risk = await scoring(payload, company_id=evidence.company_id, as_of=as_of)
                return {"risk_result": risk}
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
                    return {"risk_result": None, "scoring_failure": reason}
                delay = delays[attempt - 1]
                logging.getLogger(__name__).warning(
                    "Risk scoring %s on attempt %d; retrying in %d s.", cause, attempt, delay
                )
                await retry_sleep(delay)
                attempt += 1

    graph = _handoff_graph(intake, research, output)
    graph.add_node("risk_scoring", assess)
    graph.add_edge("enrichment", "risk_scoring")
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
    retry_sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    config: RunnableConfig | None = None,
) -> RecommendationResult:
    async def recommend(state: _CaseState) -> dict:
        evidence = state["enrichment_result"].risk_evidence
        risk = state["risk_result"]
        if risk is None:
            review = refer_scoring_failure(case_run or CaseRun(), state["scoring_failure"])
            return {"recommendation_result": review}
        if evidence is None or evidence.source_id != risk.source_id:
            raise ValueError(
                "Recommendation requires scoring and activity evidence from the same record"
            )
        facts = DecisionFacts(
            score=risk.score,
            activity=classify_activity(evidence.activity_codes),
            activity_source=evidence.source_id if evidence.activity_codes else None,
            issues=tuple(f"{issue.field}: {issue.code}" for issue in state["intake_result"].issues),
        )
        return {"recommendation_result": await recommendation(facts)}

    graph = _scoring_graph(
        intake, enrichment, scoring, records_path, as_of, RecommendationResult, retry_sleep
    )
    graph.add_node("recommendation", recommend)
    graph.add_edge("risk_scoring", "recommendation")
    graph.add_edge("recommendation", END)
    result = await graph.compile(name="underwriting_pipeline").ainvoke(
        {"documents": documents}, config=config
    )
    return RecommendationResult(
        intake_result=result["intake_result"],
        enrichment_result=result["enrichment_result"],
        risk_result=result["risk_result"],
        recommendation_result=result["recommendation_result"],
    )
