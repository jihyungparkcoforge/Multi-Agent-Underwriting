"""Match business identities and review case evidence against insurer requirements."""

import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from typing import Literal

from httpx import AsyncBaseTransport, AsyncClient
from langchain.agents import create_agent
from langchain.agents.middleware import ModelCallLimitMiddleware
from langchain.agents.structured_output import ProviderStrategy
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, ToolMessage
from langchain_core.tools import BaseTool
from langsmith import traceable
from pydantic import BaseModel, Field

from underwriting.case_memory import CaseRun
from underwriting.enrichment.discrepancy import (
    OperationsAgreement,
    OperationsDiscrepancy,
    agreement_tool,
    discrepancy_tool,
)
from underwriting.enrichment.web_research import RegistryEntry, build_research_tools
from underwriting.intake.validation import FieldEvidence
from underwriting.policy import clause_id
from underwriting.prompts import INSPECTION_REVIEW, REGISTRY_RESEARCH
from underwriting.rework import EvidenceRecheck
from underwriting.risk_scoring.policy import RiskEvidence


@dataclass(frozen=True)
class BusinessIdentity:
    company_name: str
    state: str
    operations: tuple[FieldEvidence, ...] = field(default=(), compare=False)

    rework: EvidenceRecheck | None = field(default=None, compare=False)


@dataclass(frozen=True)
class SourceRecord:
    source_id: str
    identity: BusinessIdentity


def matching_sources(
    applicant: BusinessIdentity, candidates: Sequence[SourceRecord]
) -> tuple[SourceRecord, ...]:
    """Select registry records matching both declared name and jurisdiction."""
    return tuple(record for record in candidates if record.identity == applicant)


class InspectionEvidence(BaseModel):
    """Case-scoped status from an already matched, authoritative company record."""

    source_id: str = Field(min_length=1)
    status: Literal["present", "absent", "unknown"]


class InspectionFinding(BaseModel):
    status: Literal["present", "absent", "unknown"]
    citation: str
    reason: str = Field(min_length=1)


@traceable(
    name="enrichment_inspection_review",
    process_inputs=lambda inputs: {"evidence": inputs["evidence"]},
)
async def review_inspections(
    evidence: InspectionEvidence | None,
    *,
    model: BaseChatModel,
    search: BaseTool,
    case_run: CaseRun | None = None,
) -> InspectionFinding:
    run = case_run or CaseRun()
    agent = create_agent(
        model,
        tools=[search, run.search_tool()],
        system_prompt=INSPECTION_REVIEW,
        response_format=ProviderStrategy(InspectionFinding),
        middleware=[ModelCallLimitMiddleware(run_limit=3, exit_behavior="error")],
    )

    record = evidence.model_dump_json() if evidence else "No inspection record was supplied."
    state = await agent.ainvoke({"messages": [HumanMessage(content=record)]})
    run.save_messages("inspection_review", state["messages"])

    finding = state.get("structured_response")
    if not isinstance(finding, InspectionFinding):
        raise ValueError("Enrichment returned no inspection finding")

    retrieved = {
        passage["citation"]
        for message in state["messages"]
        if isinstance(message, ToolMessage) and message.name == search.name
        for passage in (message.artifact or [])
    }
    if finding.citation != clause_id("inspections") or finding.citation not in retrieved:
        raise ValueError("Finding requires the retrieved inspection policy clause")
    if finding.status != (evidence.status if evidence else "unknown"):
        raise ValueError("Finding contradicts the available inspection evidence")
    return finding


@dataclass(frozen=True)
class EnrichmentResult:
    registry_records: tuple[SourceRecord, ...]
    risk_evidence: RiskEvidence | None = None
    discrepancies: tuple[OperationsDiscrepancy, ...] = ()
    agreement: OperationsAgreement | None = field(default=None, kw_only=True)

    @property
    def operations_status(self) -> Literal["matched", "conflicting", "unverified"]:
        if self.discrepancies:
            return "conflicting"
        return "matched" if self.agreement else "unverified"


@traceable(name="enrichment_registry_research")
async def enrichment_agent(
    applicant: BusinessIdentity,
    *,
    model: BaseChatModel,
    web_base_url: str,
    transport: AsyncBaseTransport | None = None,
    case_run: CaseRun | None = None,
) -> EnrichmentResult:
    run = case_run or CaseRun()
    async with AsyncClient(base_url=web_base_url, timeout=10, transport=transport) as client:
        company_pages: dict[str, str] = {}
        search, read = build_research_tools(client, company_pages=company_pages)
        tools = [search, read, run.search_tool()]
        if applicant.operations:
            tools.append(
                discrepancy_tool(
                    applicant.operations, company_pages, applicant.company_name, applicant.state
                )
            )

            tools.append(
                agreement_tool(
                    applicant.operations, company_pages, applicant.company_name, applicant.state
                )
            )

        agent = create_agent(
            model,
            tools=tools,
            system_prompt=REGISTRY_RESEARCH,
            middleware=[ModelCallLimitMiddleware(run_limit=6, exit_behavior="error")],
        )

        request = f"Registered name: {applicant.company_name}\nJurisdiction: {applicant.state}"
        if applicant.operations:
            request += "\nDeclared operations evidence: " + json.dumps(
                [asdict(e) for e in applicant.operations]
            )
        if applicant.rework:
            request += (
                "\nScoring requested a recheck of this evidence: "
                + applicant.rework.model_dump_json()
            )

        state = await agent.ainvoke({"messages": [HumanMessage(content=request)]})

    run.save_messages("enrichment", state["messages"])

    # Registry entries come from the pages the agent actually retrieved.
    records = {}
    for message in state["messages"]:
        if isinstance(message, ToolMessage) and isinstance(message.artifact, RegistryEntry):
            entry = message.artifact
            identity = BusinessIdentity(entry.registered_name, entry.jurisdiction)
            records[entry.source_id] = SourceRecord(entry.source_id, identity)

    discrepancies = tuple(
        m.artifact
        for m in state["messages"]
        if isinstance(m, ToolMessage) and isinstance(m.artifact, OperationsDiscrepancy)
    )
    agreement = next(
        (
            m.artifact
            for m in state["messages"]
            if isinstance(m, ToolMessage) and type(m.artifact) is OperationsAgreement
        ),
        None,
    )
    return EnrichmentResult(
        matching_sources(applicant, list(records.values())),
        discrepancies=discrepancies,
        agreement=agreement,
    )
