"""Recommend a disposition and issue a ticket for a validated human review."""

from typing import Literal

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langsmith import traceable
from pydantic import BaseModel, ConfigDict, Field

from underwriting.case_memory import CaseRun
from underwriting.policy import active_policy
from underwriting.prompts import RECOMMENDATION

Decision = Literal["approve", "deny", "escalate"]


Activity = Literal["permitted", "excluded", "unknown"]


class DecisionFacts(BaseModel):
    """Caller supplies only the current verified activity, source, score and unresolved issues."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    score: int | None = Field(strict=True, ge=0, le=100)
    activity: Activity
    activity_source: str | None
    issues: tuple[str, ...]


class Proposal(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    decision: Decision
    reason: str = Field(min_length=1)


class Recommendation(Proposal):
    ticket_id: int | None


def classify_activity(codes: tuple[str, ...]) -> Activity:
    appetite = active_policy()["activity_appetite"]
    if set(codes).intersection(appetite["excluded"]):
        return "excluded"
    if codes and set(codes).issubset(appetite["permitted"]):
        return "permitted"
    return "unknown"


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


def _persist_ticket(run: CaseRun, facts: DecisionFacts, reason: str) -> int:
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


def refer_scoring_failure(run: CaseRun, reason: str) -> Recommendation:
    facts = DecisionFacts(score=None, activity="unknown", activity_source=None, issues=(reason,))
    ticket_id = _persist_ticket(run, facts, reason)
    return Recommendation(decision="escalate", reason=reason, ticket_id=ticket_id)


@traceable(name="recommendation")
async def recommendation_agent(
    facts: DecisionFacts, *, model: BaseChatModel, case_run: CaseRun
) -> Recommendation:
    expected = required_decision(facts)
    policy = active_policy()
    prompt = RECOMMENDATION.format(
        version=policy["version"], threshold=policy["escalation_threshold"]
    )
    reply = await model.ainvoke(
        [SystemMessage(prompt), HumanMessage(facts.model_dump_json())],
        response_format=Proposal.model_json_schema(),
    )
    case_run.save_messages("recommendation", [reply])
    proposal = Proposal.model_validate_json(reply.text)
    if proposal.decision != expected:
        raise ValueError("Recommendation contradicts the verified underwriting policy")
    ticket_id = None
    if proposal.decision == "escalate":
        ticket_id = _persist_ticket(case_run, facts, proposal.reason)
    return Recommendation(**proposal.model_dump(), ticket_id=ticket_id)
