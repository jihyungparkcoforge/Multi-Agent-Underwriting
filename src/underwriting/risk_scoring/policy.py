"""Deterministic scoring for the fictional commercial-gl-v1 policy."""

from bisect import bisect_left
from calendar import monthrange
from datetime import date, timedelta
from decimal import Decimal
from typing import Annotated, Literal

from pydantic import BaseModel, Field

Money = Annotated[Decimal, Field(ge=0, allow_inf_nan=False)]
ControlStatus = Literal["present", "absent", "unknown"]


class Claim(BaseModel):
    claim_id: str = Field(min_length=1)
    occurred_on: date
    claim_type: str = Field(min_length=1)
    paid_amount: Money
    outstanding_reserve: Money


class History(BaseModel):
    complete_through: date
    claims: list[Claim]


class Financials(BaseModel):
    fiscal_year_start: date
    fiscal_year_end: date
    annual_revenue: Money
    currency: Literal["USD"]


class SafetyControls(BaseModel):
    training_and_procedures: ControlStatus
    inspection_and_work_records: ControlStatus
    incident_reporting_and_corrective_action: ControlStatus


class RiskEvidence(BaseModel):
    company_id: str
    source_id: str = Field(min_length=1)
    observed_on: date
    established_date: date
    history: History
    financials: Financials
    safety_controls: SafetyControls


def _in_year(day: date, year: int) -> date:
    return day.replace(year=year, day=min(day.day, monthrange(year, day.month)[1]))


def factor_points(record: RiskEvidence, company_id: str, as_of: date) -> dict[str, int]:
    if record.company_id != company_id:
        raise ValueError("Evidence belongs to a different company")
    if record.observed_on != as_of or record.history.complete_through != as_of:
        raise ValueError("Current evidence and a complete claim history are required")
    start = record.established_date
    if start > as_of:
        raise ValueError("Establishment date is in the future")
    years = as_of.year - start.year - (as_of < _in_year(start, as_of.year))

    financials = record.financials
    end = financials.fiscal_year_end
    first_day = financials.fiscal_year_start
    if _in_year(first_day, first_day.year + 1) != end + timedelta(
        days=1
    ) or not end <= as_of < _in_year(end, end.year + 1):
        raise ValueError("Latest completed fiscal year is required")
    if financials.annual_revenue == 0:
        raise ValueError("Zero annual revenue requires review")

    claims = record.history.claims
    if len({claim.claim_id for claim in claims}) != len(claims):
        raise ValueError("Duplicate claim ID")
    if any(claim.occurred_on > as_of for claim in claims):
        raise ValueError("Claim occurrence is in the future")
    window_start = _in_year(as_of, as_of.year - 3)
    losses = [
        claim.paid_amount + claim.outstanding_reserve
        for claim in claims
        if claim.claim_type == "general liability" and claim.occurred_on >= window_start
    ]
    points = {
        "operating_experience": 0 if years >= 5 else 5 if years >= 2 else 10,
        "claim_count": (0, 10, 18, 25)[min(len(losses), 3)],
        "largest_loss": (5, 12, 20)[bisect_left((10000, 50000), max(losses))] if losses else 0,
        "revenue": 5 * bisect_left((4000000, 7000000, 18000000), financials.annual_revenue),
    }
    for control, status in record.safety_controls.model_dump().items():
        if status == "unknown":
            raise ValueError(f"Unresolved safety control: {control}")
        points[control] = 10 if status == "absent" else 0
    return points
