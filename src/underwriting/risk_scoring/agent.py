"""Assess risk factors with a reasoning model and verify them against case evidence."""

import json
from datetime import date

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langsmith import traceable
from pydantic import BaseModel, ConfigDict, Field

from underwriting.prompts import RISK_ASSESSMENT
from underwriting.risk_scoring.policy import RiskEvidence, factor_points


class FactorAssessment(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    factor_codes: list[str]
    reason: str = Field(min_length=1)


class RiskResult(FactorAssessment):
    score: int
    source_id: str
    policy_version: str = "commercial-gl-v1"


@traceable(name="risk_scoring")
async def risk_scoring_agent(
    evidence: dict, *, company_id: str, as_of: date, model: BaseChatModel
) -> RiskResult:
    record = RiskEvidence.model_validate(evidence)
    points = factor_points(record, company_id, as_of)
    case = {"application_date": as_of.isoformat(), "evidence": record.model_dump(mode="json")}
    reply = await model.ainvoke([SystemMessage(RISK_ASSESSMENT), HumanMessage(json.dumps(case))])
    assessment = FactorAssessment.model_validate_json(reply.text)
    expected = sorted(code for code, value in points.items() if value)
    if sorted(assessment.factor_codes) != expected:
        raise ValueError("Model factor codes contradict verified evidence")
    return RiskResult(
        **assessment.model_dump(), score=sum(points.values()), source_id=record.source_id
    )
