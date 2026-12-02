"""Search synthetic public sources and verify company identity."""

import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal
from xml.etree import ElementTree

from langchain.agents import create_agent
from langchain.agents.middleware import ModelCallLimitMiddleware
from langchain.agents.structured_output import ToolStrategy
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, ToolMessage
from langchain_core.tools import BaseTool
from langsmith import traceable
from pydantic import BaseModel, Field

from underwriting.policy_search import POLICY_ID
from underwriting.prompts import INSPECTION_REVIEW

WEB_ROOT = Path(__file__).resolve().parents[2] / "data/mock/web"


@dataclass(frozen=True)
class BusinessIdentity:
    company_name: str
    state: str


@dataclass(frozen=True)
class SourceRecord:
    source_id: str
    identity: BusinessIdentity


def matching_sources(
    applicant: BusinessIdentity, candidates: Sequence[SourceRecord]
) -> tuple[SourceRecord, ...]:
    """Select registry records matching both declared name and jurisdiction."""
    return tuple(record for record in candidates if record.identity == applicant)


@dataclass(frozen=True)
class SearchResult:
    source_id: str
    title: str
    url: str
    snippet: str


def search_company_sources(query: str) -> list[SearchResult]:
    """Rank the local catalog by distinct matching words, breaking ties by source ID."""
    terms = set(re.findall(r"\w+", query.casefold()))
    matches: list[tuple[int, SearchResult]] = []
    for path in WEB_ROOT.glob("*/*.html"):
        page = ElementTree.parse(path)
        title = page.findtext("head/title", default="")
        snippet = page.findtext("body/p", default="")
        words = re.findall(r"\w+", f"{title} {snippet}".casefold())
        score = len(terms.intersection(words))
        if score:
            url = f"http://mock-web/{path.relative_to(WEB_ROOT).as_posix()}"
            matches.append((score, SearchResult(path.stem, title, url, snippet)))

    matches.sort(key=lambda match: (-match[0], match[1].source_id))
    return [result for _, result in matches]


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
    evidence: InspectionEvidence | None, *, model: BaseChatModel, search: BaseTool
) -> InspectionFinding:
    agent = create_agent(
        model,
        tools=[search],
        system_prompt=INSPECTION_REVIEW,
        response_format=ToolStrategy(InspectionFinding, handle_errors=False),
        middleware=[ModelCallLimitMiddleware(run_limit=3, exit_behavior="error")],
    )
    record = evidence.model_dump_json() if evidence else "No inspection record was supplied."
    state = await agent.ainvoke({"messages": [HumanMessage(content=record)]})
    finding = state.get("structured_response")
    if not isinstance(finding, InspectionFinding):
        raise ValueError("Enrichment returned no inspection finding")
    retrieved = {
        passage["citation"]
        for message in state["messages"]
        if isinstance(message, ToolMessage) and message.name == search.name
        for passage in (message.artifact or [])
    }
    if finding.citation != f"{POLICY_ID}#inspections" or finding.citation not in retrieved:
        raise ValueError("Finding requires the retrieved inspection policy clause")
    if finding.status != (evidence.status if evidence else "unknown"):
        raise ValueError("Finding contradicts the available inspection evidence")
    return finding
