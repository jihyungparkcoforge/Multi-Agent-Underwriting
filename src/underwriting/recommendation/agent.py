"""Recommend a disposition and issue a ticket for a validated human review."""

from typing import Literal

from langchain.agents import create_agent
from langchain.agents.middleware import ModelCallLimitMiddleware
from langchain.agents.structured_output import ProviderStrategy
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage
from langchain_core.tools import BaseTool, tool
from langsmith import traceable
from pydantic import BaseModel, ConfigDict, Field

from underwriting.case_memory import CaseRun
from underwriting.policies import active_policy
from underwriting.prompts import RECOMMENDATION

Decision = Literal["approve", "deny", "escalate"]


class DecisionFacts(BaseModel):
    """Caller supplies only the current verified activity, source, score and unresolved issues."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    score: int | None = Field(strict=True, ge=0, le=100)
    activity: Literal["permitted", "excluded", "unknown"]
    activity_source: str | None
    issues: tuple[str, ...]


class Proposal(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    decision: Decision
    reason: str = Field(min_length=1)


class Recommendation(Proposal):
    ticket_id: int | None


def required_decision(facts: DecisionFacts) -> Decision:
    if facts.activity == "excluded" and facts.activity_source:
        return "deny"
    if (
        facts.issues
        or facts.activity != "permitted"
        or not facts.activity_source
        or facts.score is None
    ):
        return "escalate"
    return "approve" if facts.score < active_policy()["escalation_threshold"] else "escalate"


def _review_ticket_tool(run: CaseRun, facts: DecisionFacts, reason: str) -> BaseTool:
    @tool
    def create_human_review_ticket() -> int:
        """Persist the validated escalation once for this case run and return its ticket ID."""
        with run.connection() as db:
            db.execute("""CREATE TABLE IF NOT EXISTS review_tickets (
                id INTEGER PRIMARY KEY, case_id TEXT NOT NULL, run_id TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'open', created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                facts TEXT NOT NULL, reason TEXT NOT NULL, UNIQUE(case_id, run_id))""")
            db.execute(
                """INSERT INTO review_tickets(case_id,run_id,facts,reason)
                       VALUES (?,?,?,?) ON CONFLICT(case_id,run_id) DO NOTHING""",
                (run.case_id, run.run_id, facts.model_dump_json(), reason),
            )
            return db.execute(
                "SELECT id FROM review_tickets WHERE case_id=? AND run_id=?",
                (run.case_id, run.run_id),
            ).fetchone()[0]

    return create_human_review_ticket


@traceable(name="recommendation")
async def recommendation_agent(
    facts: DecisionFacts, *, model: BaseChatModel, case_run: CaseRun
) -> Recommendation:
    agent = create_agent(
        model,
        tools=[case_run.search_tool()],
        system_prompt=RECOMMENDATION.format(
            version=active_policy()["version"], threshold=active_policy()["escalation_threshold"]
        ),
        response_format=ProviderStrategy(Proposal),
        middleware=[ModelCallLimitMiddleware(run_limit=3, exit_behavior="error")],
    )
    state = await agent.ainvoke({"messages": [HumanMessage(facts.model_dump_json())]})
    case_run.save_messages("recommendation", state["messages"])
    proposal = state.get("structured_response")
    if not isinstance(proposal, Proposal):
        raise ValueError("Missing final recommendation")
    if proposal.decision != required_decision(facts):
        raise ValueError("Recommendation contradicts the verified underwriting policy")
    ticket_id = None
    if proposal.decision == "escalate":
        ticket_id = await _review_ticket_tool(case_run, facts, proposal.reason).ainvoke({})
    return Recommendation(**proposal.model_dump(), ticket_id=ticket_id)
