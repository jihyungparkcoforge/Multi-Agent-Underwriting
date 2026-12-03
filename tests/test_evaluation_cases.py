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


@pytest.fixture
def case_record(case):
    records = json.loads((ROOT / "data/enrichment.json").read_text())
    return RiskEvidence.model_validate(
        next(row for row in records if row["company_id"] == case["company_id"])
    )


@pytest.mark.parametrize("case", CASES, ids=[c["company_id"] for c in CASES])
def test_case_evidence_matches_hand_calculated_score(case, case_record):
    as_of = date.fromisoformat(EXPECTED["application_date"])

    points = factor_points(case_record, case["company_id"], as_of)

    assert sum(points.values()) == case["score"]


@pytest.mark.parametrize("case", CASES, ids=[c["company_id"] for c in CASES])
def test_case_expected_score_yields_labeled_decision(case, case_record):
    facts = DecisionFacts(
        score=case["score"],
        activity=classify_activity(case_record.activity_codes),
        activity_source=case_record.source_id,
        issues=(),
    )

    decision = required_decision(facts)

    assert decision == case["decision"]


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


@pytest.mark.parametrize(
    "record",
    json.loads((ROOT / "data/enrichment.json").read_text()),
    ids=lambda row: row["company_id"],
)
def test_company_existed_at_start_of_reported_fiscal_year(record):
    assert record["established_date"] <= record["financials"]["fiscal_year_start"]


@pytest.mark.parametrize("company", ["M", "U"], ids=["two-claims", "three-claims"])
def test_multi_claim_fixture_distinguishes_largest_loss_from_aggregate(company):
    from bisect import bisect_left

    records = json.loads((ROOT / "data/enrichment.json").read_text())
    claims = next(row["history"]["claims"] for row in records if row["company_id"] == company)
    limits = json.loads((ROOT / "src/underwriting/policy.json").read_text())["metrics"][
        "largest_loss"
    ]["upper_bounds_inclusive"]

    losses = [claim["paid_amount"] + claim["outstanding_reserve"] for claim in claims]

    assert bisect_left(limits, max(losses)) < bisect_left(limits, sum(losses))
