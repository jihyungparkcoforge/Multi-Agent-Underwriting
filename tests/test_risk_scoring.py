"""Standalone risk assessment under the fictional commercial liability policy."""

from datetime import date

import pytest
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage

from underwriting import risk_scoring


@pytest.fixture
def verified_record():
    return {
        "company_id": "A",
        "source_id": "registry-A",
        "observed_on": "2026-12-01",
        "established_date": "2018-12-01",
        "history": {"complete_through": "2026-12-01", "claims": []},
        "financials": {
            "fiscal_year_start": "2025-01-01",
            "fiscal_year_end": "2025-12-31",
            "annual_revenue": "4000000",
            "currency": "USD",
        },
        "safety_controls": {
            "training_and_procedures": "present",
            "inspection_and_work_records": "present",
            "incident_reporting_and_corrective_action": "present",
        },
    }


def _assessment(codes):
    # Script only the model's factor selection. Evidence validation and scoring run normally.
    import json

    content = json.dumps({"factor_codes": codes, "reason": "Assessment from the submitted facts."})
    return FakeMessagesListChatModel(responses=[AIMessage(content=content)])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("revenue", "codes", "points"),
    [
        pytest.param("4000000", [], 0, id="at-4m"),
        pytest.param("4000000.01", ["revenue"], 5, id="above-4m"),
        pytest.param("7000000", ["revenue"], 5, id="at-7m"),
        pytest.param("7000000.01", ["revenue"], 10, id="above-7m"),
        pytest.param("18000000", ["revenue"], 10, id="at-18m"),
        pytest.param("18000000.01", ["revenue"], 15, id="above-18m"),
    ],
)
async def test_risk_scoring_assigns_points_at_revenue_boundary(
    verified_record, revenue, codes, points
):
    verified_record["financials"]["annual_revenue"] = revenue

    result = await risk_scoring.risk_scoring_agent(
        verified_record, company_id="A", as_of=date(2026, 12, 1), model=_assessment(codes)
    )

    assert result.score == points
