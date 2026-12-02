"""The first underwriting workflow connects validated PDF intake to registry research."""

from collections.abc import Awaitable, Callable, Sequence
from typing import TypedDict

from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph

from underwriting.enrichment import BusinessIdentity, EnrichmentResult
from underwriting.intake import IntakeValidationError
from underwriting.intake.pdf import PdfDocument
from underwriting.intake.validation import PdfIntakeResult


class _Submission(TypedDict):
    documents: Sequence[PdfDocument]


class HandoffResult(TypedDict):
    intake_result: PdfIntakeResult
    enrichment_result: EnrichmentResult


class _CaseState(_Submission, HandoffResult):
    pass


async def run_intake_enrichment(
    documents: Sequence[PdfDocument],
    *,
    intake: Callable[[Sequence[PdfDocument]], Awaitable[PdfIntakeResult]],
    enrichment: Callable[[BusinessIdentity], Awaitable[EnrichmentResult]],
    config: RunnableConfig | None = None,
) -> HandoffResult:
    async def extract(state: _Submission) -> dict:
        return {"intake_result": await intake(state["documents"])}

    async def research(state: _CaseState) -> dict:
        fields = state["intake_result"].fields
        company, jurisdiction = fields["company_name"], fields["state"]
        if not isinstance(company, str) or not isinstance(jurisdiction, str):
            raise IntakeValidationError("Registry research requires a company name and state")
        applicant = BusinessIdentity(company, jurisdiction)
        return {"enrichment_result": await enrichment(applicant)}

    graph = StateGraph(_CaseState, input_schema=_Submission, output_schema=HandoffResult)
    graph.add_node("intake", extract)
    graph.add_node("enrichment", research)
    graph.add_edge(START, "intake")
    graph.add_edge("intake", "enrichment")
    graph.add_edge("enrichment", END)
    workflow = graph.compile(name="intake_enrichment")
    result = await workflow.ainvoke({"documents": documents}, config=config)
    return HandoffResult(
        intake_result=result["intake_result"], enrichment_result=result["enrichment_result"]
    )
