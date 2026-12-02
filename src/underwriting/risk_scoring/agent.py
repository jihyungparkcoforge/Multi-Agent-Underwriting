"""Assess risk factors with a reasoning model and verify them against case evidence."""

import json
from datetime import date

from langchain.agents import create_agent
from langchain.agents.middleware import ModelCallLimitMiddleware
from langchain.agents.structured_output import ProviderStrategy
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, ToolMessage
from langsmith import traceable
from pydantic import BaseModel, ConfigDict, Field

from underwriting.case_memory import CaseRun
from underwriting.policies import active_policy, clause_id
from underwriting.prompts import RISK_ASSESSMENT
from underwriting.risk_scoring.policy import RiskEvidence, factor_points
from underwriting.risk_scoring.rules import get_scoring_rules


class FactorAssessment(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    factor_codes: list[str]
    reason: str = Field(min_length=1)


class RiskResult(FactorAssessment):
    score: int
    source_id: str
    policy_version: str = Field(default_factory=lambda: active_policy()["version"])
    reviewed_clauses: list[str]


@traceable(name="risk_scoring")
async def risk_scoring_agent(
    evidence: dict,
    *,
    company_id: str,
    as_of: date,
    model: BaseChatModel,
    case_run: CaseRun | None = None,
) -> RiskResult:
    record = RiskEvidence.model_validate(evidence)
    points = factor_points(record, company_id, as_of)
    case = {"application_date": as_of.isoformat(), "evidence": record.model_dump(mode="json")}
    run = case_run or CaseRun()
    agent = create_agent(
        model,
        tools=[get_scoring_rules, run.search_tool()],
        system_prompt=RISK_ASSESSMENT,
        response_format=ProviderStrategy(FactorAssessment),
        middleware=[ModelCallLimitMiddleware(run_limit=3, exit_behavior="error")],
    )
    state = await agent.ainvoke({"messages": [HumanMessage(json.dumps(case))]})
    run.save_messages("risk_scoring", state["messages"])
    reviewed = {
        citation
        for message in state["messages"]
        if isinstance(message, ToolMessage)
        and message.name == get_scoring_rules.name
        and message.status == "success"
        for citation in (message.artifact or [])
    }
    required = [clause_id(metric) for metric in active_policy()["metrics"]]
    if reviewed != set(required):
        raise ValueError("Assessment requires all current scoring rules")
    assessment = state.get("structured_response")
    if not isinstance(assessment, FactorAssessment):
        raise ValueError("Missing final risk assessment")
    expected = sorted(code for code, value in points.items() if value)
    if sorted(assessment.factor_codes) != expected:
        raise ValueError("Model factor codes contradict verified evidence")
    return RiskResult(
        **assessment.model_dump(),
        score=sum(points.values()),
        source_id=record.source_id,
        reviewed_clauses=required,
    )
