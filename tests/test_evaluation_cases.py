"""Check the independent synthetic case labels against the versioned policy."""

import json
from datetime import date
from pathlib import Path

import pytest

from underwriting.recommendation import DecisionFacts, required_decision
from underwriting.recommendation.agent import classify_activity
from underwriting.risk_scoring.policy import RiskEvidence, factor_points

ROOT = Path(__file__).resolve().parents[1]
EXPECTED = json.loads((ROOT / "evaluation/policy-cases.json").read_text())
CASES = EXPECTED["cases"]


def test_evaluation_contains_twenty_distinct_companies():
    assert len({case["company_id"] for case in CASES}) == 20


def test_evaluation_covers_five_named_policy_edges():
    edges = {case["edge_case"] for case in CASES if "edge_case" in case}

    assert edges == {
        "inclusive-revenue-band",
        "referral-threshold",
        "mixed-activity-exclusion",
        "unlisted-activity",
        "claim-window-start",
    }


@pytest.mark.parametrize("case", CASES, ids=[c["company_id"] for c in CASES])
def test_case_evidence_matches_hand_calculated_score_and_decision(case):
    records = json.loads((ROOT / "data/enrichment.json").read_text())
    company = case["company_id"]
    record = RiskEvidence.model_validate(
        next(row for row in records if row["company_id"] == company)
    )

    points = factor_points(record, company, date.fromisoformat(EXPECTED["application_date"]))
    score = sum(points.values())
    facts = DecisionFacts(
        score=score,
        activity=classify_activity(record.activity_codes),
        activity_source=record.source_id,
        issues=(),
    )

    assert (score, required_decision(facts)) == (case["score"], case["decision"])


@pytest.mark.slow
@pytest.mark.asyncio
@pytest.mark.parametrize("case", CASES, ids=[c["company_id"] for c in CASES])
async def test_registry_page_identifies_company_in_application(case, mock_web_url):
    from httpx import AsyncClient

    from underwriting.enrichment.web_research import build_research_tools

    applications = json.loads((ROOT / "data/applications.json").read_text())
    records = json.loads((ROOT / "data/enrichment.json").read_text())
    applicant = next(row for row in applications if row["company_id"] == case["company_id"])
    record = next(row for row in records if row["company_id"] == case["company_id"])

    async with AsyncClient(base_url=mock_web_url) as client:
        search, read = build_research_tools(client)
        await search.ainvoke({"query": applicant["company_name"]})
        page = await read.ainvoke({"source_id": record["registry_source_id"]})

    assert f"Registered name {applicant['company_name']}" in page
