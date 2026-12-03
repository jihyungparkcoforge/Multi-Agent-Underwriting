"""Assess risk factors with a reasoning model and verify them against case evidence."""

import json
from datetime import date

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langsmith import traceable
from pydantic import BaseModel, ConfigDict, Field

from underwriting.case_memory import CaseRun
from underwriting.policy import active_policy, clause_id
from underwriting.prompts import RISK_ASSESSMENT
from underwriting.rework import EvidenceRecheck, RecheckRequested
from underwriting.risk_scoring.policy import RiskEvidence, factor_points


class FactorAssessment(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    factor_codes: list[str]
    reason: str = Field(min_length=1)


class ScoringReply(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    factor_codes: list[str] | None = None
    reason: str | None = None
    rework: EvidenceRecheck | None = None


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
    if "inspection_review" in evidence:
        case["inspection_review"] = evidence["inspection_review"]

    policy = active_policy()
    scoring_policy = {
        "version": policy["version"],
        "claim_window_years": policy["claim_window_years"],
        "rules": policy["metrics"],
    }

    reply = await model.ainvoke(
        [
            SystemMessage(RISK_ASSESSMENT + "\n" + json.dumps(scoring_policy)),
            HumanMessage(json.dumps(case)),
        ],
        response_format=ScoringReply.model_json_schema(),
    )

    run = case_run or CaseRun()
    run.save_messages("risk_scoring", [reply])

    response = ScoringReply.model_validate_json(reply.text)

    # The workflow sends a valid recheck request back to enrichment.
    if response.rework is not None:
        if response.factor_codes is not None or response.rework.source_id != record.source_id:
            raise ValueError("Rework must identify the current evidence and omit factor codes")
        raise RecheckRequested(response.rework)

    assessment = FactorAssessment.model_validate(response.model_dump(exclude={"rework"}))
    expected = sorted(code for code, value in points.items() if value)
    if sorted(assessment.factor_codes) != expected:
        raise ValueError("Model factor codes contradict verified evidence")

    return RiskResult(
        **assessment.model_dump(),
        score=sum(points.values()),
        source_id=record.source_id,
        reviewed_clauses=[clause_id(metric) for metric in policy["metrics"]],
    )
