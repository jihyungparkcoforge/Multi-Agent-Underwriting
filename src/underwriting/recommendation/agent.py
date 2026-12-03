"""Recommend a disposition and issue a ticket for a validated human review."""

from typing import Literal

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langsmith import traceable
from pydantic import BaseModel, ConfigDict, Field

from underwriting.case_memory import CaseRun
from underwriting.policy import active_policy
from underwriting.prompts import RECOMMENDATION
from underwriting.recommendation.tickets import open_ticket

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
    ticket_uuid: str | None = None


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


def refer_failure(run: CaseRun, reason: str, facts: DecisionFacts | None = None) -> Recommendation:
    if facts is None:
        facts = DecisionFacts(
            score=None, activity="unknown", activity_source=None, issues=(reason,)
        )

    ticket_id, ticket_uuid = open_ticket(run, facts.model_dump_json(), reason)
    return Recommendation(
        decision="escalate", reason=reason, ticket_id=ticket_id, ticket_uuid=ticket_uuid
    )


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

    ticket_id, ticket_uuid = None, None
    if proposal.decision == "escalate":
        ticket_id, ticket_uuid = open_ticket(case_run, facts.model_dump_json(), proposal.reason)

    return Recommendation(**proposal.model_dump(), ticket_id=ticket_id, ticket_uuid=ticket_uuid)
