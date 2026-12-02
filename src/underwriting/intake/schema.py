"""Shared extraction schema for provider output and local validation."""

from datetime import date
from decimal import Decimal
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

FieldName = Literal[
    "company_name",
    "company_description",
    "state",
    "lob",
    "annual_revenue",
    "number_of_employees",
    "total_payroll",
    "number_of_vehicles",
    "building_construction",
    "currency",
    "fiscal_year_start",
    "fiscal_year_end",
]
Text = Annotated[str, Field(min_length=1)]
Count = Annotated[int, Field(ge=0)]
Money = Annotated[str, Field(pattern=r"^-?[0-9]+(?:\.[0-9]+)?$")]


class IntakeValidationError(ValueError):
    """The model response does not satisfy the intake output contract."""


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class ExtractedFields(StrictModel):
    company_name: Text | None
    company_description: Text | None
    state: Text | None
    lob: Text | None
    annual_revenue: Money | None
    number_of_employees: Count | None
    total_payroll: Money | None
    number_of_vehicles: Count | None
    building_construction: Text | None
    currency: Text | None
    fiscal_year_start: Text | None
    fiscal_year_end: Text | None

    @field_validator("*")
    @classmethod
    def reject_blank(cls, value: object) -> object:
        if isinstance(value, str) and not value.strip():
            raise ValueError("must not be blank")
        return value

    @field_validator("annual_revenue", "total_payroll")
    @classmethod
    def nonnegative_money(cls, value: str | None) -> str | None:
        if value is not None and Decimal(value) < 0:
            raise ValueError("must be nonnegative")
        return value

    @field_validator("fiscal_year_start", "fiscal_year_end")
    @classmethod
    def iso_date(cls, value: str | None) -> str | None:
        if value is not None and date.fromisoformat(value).isoformat() != value:
            raise ValueError("must be an ISO date")
        return value


class Evidence(StrictModel):
    field: FieldName
    document_id: Text
    page: Annotated[int, Field(ge=1)]
    quote: Annotated[str, Field(min_length=1, max_length=300)]


class Issue(StrictModel):
    field: FieldName
    code: Literal["missing", "conflicting", "ambiguous", "unreadable"]


class Extraction(StrictModel):
    fields: ExtractedFields
    evidence: list[Evidence]
    business_summary: Annotated[str, Field(min_length=1, max_length=500)]
    issues: list[Issue]
    reason: Annotated[str, Field(max_length=300)]

    @field_validator("business_summary")
    @classmethod
    def summary_not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("business_summary must not be blank")
        return value
