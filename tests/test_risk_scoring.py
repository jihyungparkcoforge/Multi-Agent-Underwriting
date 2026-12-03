"""Standalone risk assessment under the fictional commercial liability policy."""

import json
from datetime import date

import pytest
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage
from pydantic import ValidationError

from underwriting import risk_scoring
from underwriting.risk_scoring.policy import RiskEvidence, factor_points

AS_OF = date(2026, 12, 1)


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


METRICS = ("operating_experience", "claim_count", "largest_loss", "revenue", "safety_controls")


def _assessment(codes):
    # Script only the final model response. The scorer must supply its own rules.
    content = json.dumps({"factor_codes": codes, "reason": "Assessment from the submitted facts."})
    return FakeMessagesListChatModel(responses=[AIMessage(content=content)])


def _claim(identifier, occurred="2026-01-01", paid: str | None = "0", reserve="0"):
    return {
        "claim_id": identifier,
        "occurred_on": occurred,
        "claim_type": "general liability",
        "paid_amount": paid,
        "outstanding_reserve": reserve,
    }


@pytest.mark.parametrize(
    ("revenue", "points"),
    [
        pytest.param("4000000", 0, id="at-4m"),
        pytest.param("4000000.01", 5, id="above-4m"),
        pytest.param("7000000", 5, id="at-7m"),
        pytest.param("7000000.01", 10, id="above-7m"),
        pytest.param("18000000", 10, id="at-18m"),
        pytest.param("18000000.01", 15, id="above-18m"),
    ],
)
def test_factor_points_assigns_points_at_revenue_boundary(verified_record, revenue, points):
    verified_record["financials"]["annual_revenue"] = revenue
    record = RiskEvidence.model_validate(verified_record)

    result = factor_points(record, company_id="A", as_of=AS_OF)

    assert result["revenue"] == points


@pytest.mark.parametrize(
    ("start", "points"),
    [("2024-12-02", 10), ("2024-12-01", 5), ("2021-12-02", 5), ("2021-12-01", 0)],
    ids=["before-two-years", "two-years", "before-five-years", "five-years"],
)
def test_factor_points_counts_completed_years(verified_record, start, points):
    verified_record["established_date"] = start
    record = RiskEvidence.model_validate(verified_record)

    result = factor_points(record, company_id="A", as_of=AS_OF)

    assert result["operating_experience"] == points


@pytest.mark.parametrize(
    ("claims", "expected"),
    [
        ([_claim("old", "2023-11-30")], 0),
        ([_claim("a", "2023-12-01", "9000", "1000")], 15),
        ([_claim("a", "2026-12-01", "10000", "0.01")], 22),
        ([_claim("a", paid="50000"), _claim("b", paid="40000")], 30),
        ([_claim("a", paid="50000", reserve="0.01"), _claim("b"), _claim("c")], 45),
    ],
    ids=[
        "before-window",
        "window-start-at-10k",
        "window-end-above-10k",
        "two-claims-max-50k",
        "three-claims-above-50k",
    ],
)
def test_factor_points_uses_claim_count_and_largest_in_window_loss(
    verified_record, claims, expected
):
    verified_record["history"]["claims"] = claims
    record = RiskEvidence.model_validate(verified_record)

    result = factor_points(record, company_id="A", as_of=AS_OF)

    assert result["claim_count"] + result["largest_loss"] == expected


@pytest.mark.parametrize(
    "control",
    [
        "training_and_procedures",
        "inspection_and_work_records",
        "incident_reporting_and_corrective_action",
    ],
)
def test_factor_points_adds_ten_for_confirmed_absent_control(verified_record, control):
    verified_record["safety_controls"][control] = "absent"
    record = RiskEvidence.model_validate(verified_record)

    result = factor_points(record, company_id="A", as_of=AS_OF)

    assert result[control] == 10


@pytest.mark.parametrize(
    ("section", "key", "value", "message"),
    [
        ("financials", "annual_revenue", "0", "Zero annual revenue"),
        ("financials", "fiscal_year_start", "2025-02-01", "fiscal year"),
        ("safety_controls", "inspection_and_work_records", "unknown", "Unresolved safety control"),
        ("history", "complete_through", "2026-11-30", "complete claim history"),
        ("history", "claims", [_claim("dup"), _claim("dup")], "Duplicate claim ID"),
        ("history", "claims", [_claim("future", "2026-12-02")], "future"),
    ],
    ids=[
        "zero-revenue",
        "inconsistent-period",
        "unknown-inspection",
        "stale-ledger",
        "duplicate-id",
        "future-claim",
    ],
)
def test_factor_points_rejects_unverified_facts(verified_record, section, key, value, message):
    verified_record[section][key] = value

    record = RiskEvidence.model_validate(verified_record)

    with pytest.raises(ValueError, match=message):
        factor_points(record, company_id="A", as_of=AS_OF)


@pytest.mark.parametrize(
    ("section", "field", "value", "message"),
    [
        pytest.param("financials", "annual_revenue", "-1", "annual_revenue", id="negative-revenue"),
        pytest.param(
            "history", "claims", [_claim("a", paid=None)], "paid_amount", id="unknown-loss"
        ),
    ],
)
def test_risk_evidence_rejects_invalid_amount(verified_record, section, field, value, message):
    verified_record[section][field] = value

    with pytest.raises(ValidationError, match=message):
        RiskEvidence.model_validate(verified_record)


def test_factor_points_rejects_other_company_evidence(verified_record):
    record = RiskEvidence.model_validate(verified_record)

    with pytest.raises(ValueError, match="different company"):
        factor_points(record, company_id="B", as_of=AS_OF)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "codes",
    [[], ["revenue", "revenue"], ["claim_count"]],
    ids=["omitted", "duplicate", "unsupported"],
)
async def test_risk_scoring_rejects_contradictory_factor_codes(verified_record, codes):
    verified_record["financials"]["annual_revenue"] = "5000000"

    with pytest.raises(ValueError, match="factor codes"):
        await risk_scoring.risk_scoring_agent(
            verified_record, company_id="A", as_of=AS_OF, model=_assessment(codes)
        )


@pytest.mark.asyncio
async def test_risk_scoring_sums_all_applicable_factors_for_repair_shop(verified_record):
    verified_record["established_date"] = "2023-12-01"
    verified_record["history"]["claims"] = [_claim("b1", paid="15000", reserve="5000")]
    verified_record["financials"]["annual_revenue"] = "5000000"
    verified_record["safety_controls"]["inspection_and_work_records"] = "absent"
    model = _assessment(
        [
            "operating_experience",
            "claim_count",
            "largest_loss",
            "revenue",
            "inspection_and_work_records",
        ]
    )

    result = await risk_scoring.risk_scoring_agent(
        verified_record, company_id="A", as_of=AS_OF, model=model
    )

    assert result.score == 42


@pytest.mark.asyncio
async def test_risk_scoring_records_versioned_clauses_supplied_to_model(verified_record):
    result = await risk_scoring.risk_scoring_agent(
        verified_record, company_id="A", as_of=AS_OF, model=_assessment([])
    )

    assert result.reviewed_clauses == [f"commercial-gl-v1#{metric}" for metric in METRICS]


@pytest.mark.asyncio
async def test_risk_scoring_returns_zero_when_no_factors_apply(verified_record):
    model = _assessment([])

    result = await risk_scoring.risk_scoring_agent(
        verified_record, company_id="A", as_of=AS_OF, model=model
    )

    assert result.score == 0


@pytest.mark.asyncio
async def test_risk_scoring_accepts_revenue_code_copied_from_supplied_rules(verified_record):
    class _RuleReader(FakeMessagesListChatModel):
        # Reproduce the live model's choice to copy the identifier from its policy input.
        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            rules = json.loads(messages[0].text.splitlines()[-1])["rules"]
            code = next(key for key in rules if key.endswith("revenue"))
            self.responses = [
                AIMessage(content=json.dumps({"factor_codes": [code], "reason": "Revenue band."}))
            ]
            return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)

    verified_record["financials"]["annual_revenue"] = "5000000"
    model = _RuleReader(responses=[])

    result = await risk_scoring.risk_scoring_agent(
        verified_record, company_id="A", as_of=AS_OF, model=model
    )

    assert result.factor_codes == ["revenue"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "change",
    [
        pytest.param({"factor_codes": []}, id="score-alongside-recheck"),
        pytest.param(
            {
                "rework": {
                    "field": "financials",
                    "source_id": "other-case",
                    "reason": "Verify revenue.",
                }
            },
            id="wrong-evidence-source",
        ),
    ],
)
async def test_scoring_rejects_invalid_recheck(verified_record, change):
    rework = {
        "field": "financials",
        "source_id": verified_record["source_id"],
        "reason": "Verify revenue.",
    }
    # Replace the model reply so the real scorer validates a malformed recheck.
    reply = AIMessage(content=json.dumps({"rework": rework, **change}))
    model = FakeMessagesListChatModel(responses=[reply])

    with pytest.raises(ValueError, match="current evidence and omit factor codes"):
        await risk_scoring.risk_scoring_agent(
            verified_record, company_id="A", as_of=AS_OF, model=model
        )


def test_factor_points_rejects_business_established_after_snapshot(verified_record):
    verified_record["established_date"] = "2026-12-02"
    record = RiskEvidence.model_validate(verified_record)

    with pytest.raises(ValueError, match="Establishment date is in the future"):
        factor_points(record, "A", AS_OF)


def test_new_policy_metric_requires_scoring_implementation(verified_record, monkeypatch):
    from underwriting.policy import active_policy

    record = RiskEvidence.model_validate(verified_record)
    monkeypatch.setitem(active_policy()["metrics"], "new_metric", {})

    with pytest.raises(ValueError, match="No scoring implementation for.*new_metric"):
        factor_points(record, "A", AS_OF)


@pytest.mark.parametrize("kind", ["General Liability", " general liability "], ids=["case", "space"])
def test_repair_shop_claim_spelling_preserves_score(kind):
    from pathlib import Path

    rows = json.loads((Path(__file__).resolve().parents[1] / "data/enrichment.json").read_text())
    repair = next(record for record in rows if record["company_id"] == "B")
    repair["history"]["claims"][0]["claim_type"] = kind

    points = factor_points(RiskEvidence.model_validate(repair), "B", AS_OF)

    assert sum(points.values()) == 42


def test_unknown_claim_type_requires_review(verified_record):
    verified_record["history"]["claims"] = [{**_claim("b1"), "claim_type": "general liabilty"}]

    with pytest.raises(ValidationError, match="claim_type"):
        RiskEvidence.model_validate(verified_record)


def test_property_claim_is_excluded_from_liability_score(verified_record):
    verified_record["history"]["claims"] = [{**_claim("p1"), "claim_type": "property"}]
    record = RiskEvidence.model_validate(verified_record)

    assert factor_points(record, "A", AS_OF)["claim_count"] == 0
