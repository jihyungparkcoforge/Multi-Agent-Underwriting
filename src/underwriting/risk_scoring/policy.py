"""Deterministic scoring for the active commercial policy."""

from bisect import bisect_left
from calendar import monthrange
from datetime import date, timedelta
from decimal import Decimal
from typing import Annotated, Literal

from pydantic import BaseModel, Field, field_validator

from underwriting.policy import active_policy
from underwriting.rework import EvidenceRecheck, RecheckRequested

Money = Annotated[Decimal, Field(ge=0, allow_inf_nan=False)]
ControlStatus = Literal["present", "absent", "unknown"]


class Claim(BaseModel):
    claim_id: str = Field(min_length=1)
    occurred_on: date
    claim_type: Literal["general liability", "property", "commercial auto", "workers compensation"]
    paid_amount: Money
    outstanding_reserve: Money

    @field_validator("claim_type", mode="before")
    @classmethod
    def normalize_claim_type(cls, value: object) -> object:
        return " ".join(value.casefold().split()) if isinstance(value, str) else value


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
    activity_codes: tuple[str, ...] = ()
    company_id: str
    source_id: str = Field(min_length=1)
    observed_on: date
    established_date: date
    history: History
    financials: Financials
    safety_controls: SafetyControls


def _band_points(metric: str, value: int | Decimal) -> int:
    rule = active_policy()["metrics"][metric]
    return rule["points_by_band"][bisect_left(rule["upper_bounds_inclusive"], value)]


def _in_year(day: date, year: int) -> date:
    return day.replace(year=year, day=min(day.day, monthrange(year, day.month)[1]))


def factor_points(record: RiskEvidence, company_id: str, as_of: date) -> dict[str, int]:
    if record.company_id != company_id:
        raise ValueError("Evidence belongs to a different company")
    if record.observed_on > as_of:
        raise ValueError("Evidence snapshot is later than the review date")
    if record.history.complete_through != as_of:
        raise ValueError(
            f"A complete claim history through {as_of} is required; "
            f"ledger complete through {record.history.complete_through}"
        )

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

    policy = active_policy()
    window_start = _in_year(as_of, as_of.year - policy["claim_window_years"])
    losses = [
        claim.paid_amount + claim.outstanding_reserve
        for claim in claims
        if claim.claim_type == "general liability" and claim.occurred_on >= window_start
    ]

    points = {
        "operating_experience": _band_points("operating_experience", years),
        "claim_count": _band_points("claim_count", len(losses)),
        "largest_loss": _band_points("largest_loss", max(losses))
        if losses
        else policy["metrics"]["largest_loss"]["no_claims_points"],
        "revenue": _band_points("revenue", financials.annual_revenue),
    }
    if missing := policy["metrics"].keys() - points.keys() - {"safety_controls"}:
        raise ValueError(f"No scoring implementation for: {sorted(missing)}")

    for control, status in record.safety_controls.model_dump().items():
        if status == "unknown":
            raise RecheckRequested(
                EvidenceRecheck(
                    field="safety_controls",
                    source_id=record.source_id,
                    reason=f"Unresolved safety control: {control}",
                )
            )
        points[control] = policy["metrics"]["safety_controls"]["points_by_status"][status]
    return points
