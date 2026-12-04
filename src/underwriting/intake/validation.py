"""Validate extracted declarations against their cited PDF evidence."""

import re
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from decimal import Decimal
from types import MappingProxyType
from typing import Literal

from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool

from underwriting import prompts
from underwriting.intake.schema import Extraction, IntakeValidationError


@dataclass(frozen=True)
class FieldEvidence:
    field: str
    document_id: str
    page: int
    quote: str


@dataclass(frozen=True)
class FieldIssue:
    field: str
    code: Literal["missing", "conflicting", "ambiguous", "unreadable"]


@dataclass(frozen=True)
class PdfIntakeResult:
    fields: Mapping[str, str | int | None]
    evidence: tuple[FieldEvidence, ...]
    business_summary: str
    issues: tuple[FieldIssue, ...]
    reason: str

    def as_report(self) -> dict[str, object]:
        return {
            "fields": dict(self.fields),
            "evidence": [asdict(item) for item in self.evidence],
            "business_summary": self.business_summary,
            "issues": [asdict(item) for item in self.issues],
            "reason": self.reason,
        }


@tool(
    args_schema=Extraction,
    description=prompts.VALIDATE_EXTRACTION_DESCRIPTION,
    response_format="content_and_artifact",
)
def validate_extraction(
    config: RunnableConfig, **draft: object
) -> tuple[str, PdfIntakeResult | None]:
    """Check the draft against the submitted pages supplied by the intake workflow."""
    pages = config.get("configurable", {})["submitted_pages"]
    extraction = Extraction.model_validate(draft)
    fields = extraction.fields.model_dump()
    if all(value is None for value in fields.values()):
        return "The draft contains no supported declarations.", None

    try:
        _validate_references(extraction, pages, fields)
    except IntakeValidationError as error:
        return str(error), None

    return "Extraction validated.", PdfIntakeResult(
        fields=MappingProxyType(fields),
        evidence=tuple(FieldEvidence(**item.model_dump()) for item in extraction.evidence),
        business_summary=extraction.business_summary,
        issues=tuple(FieldIssue(**item.model_dump()) for item in extraction.issues),
        reason=extraction.reason,
    )


def _validate_references(
    extraction: Extraction, pages: Mapping[tuple[str, int], str], fields: Mapping[str, object]
) -> None:
    for item in extraction.evidence:
        page = pages.get((item.document_id, item.page))
        if page is None:
            raise IntakeValidationError("evidence references an unsubmitted document or page")
        if not item.quote.strip():
            raise IntakeValidationError("evidence quote must not be blank")
        quote = " ".join(item.quote.split())
        if page and quote not in page:
            raise IntakeValidationError(f"{item.field} evidence quote was not found on cited page")

    issue_keys = [(item.field, item.code) for item in extraction.issues]
    if len(issue_keys) != len(set(issue_keys)):
        raise IntakeValidationError("issues contains duplicates")

    covered = {item.field for item in extraction.evidence}
    unresolved = {item.field for item in extraction.issues}
    for name, value in fields.items():
        if value is not None and name not in covered:
            raise IntakeValidationError(f"{name} requires evidence")
        if value is not None and name in unresolved:
            raise IntakeValidationError(f"{name} must be null when unresolved")
        if value is None and name not in unresolved:
            raise IntakeValidationError(f"{name} requires an unresolved issue")

    # Identity citations contain the complete value, so a shorter business name cannot match.
    for name in ("company_name", "state"):
        value = fields[name]
        if isinstance(value, str):
            expected = " ".join(value.casefold().split())
            if not any(
                item.field == name and " ".join(item.quote.casefold().split()) == expected
                for item in extraction.evidence
            ):
                raise IntakeValidationError(f"{name} requires a citation of the complete value")

    for name in ("annual_revenue", "total_payroll", "number_of_employees", "number_of_vehicles"):
        value = fields[name]
        if isinstance(value, (str, int)):
            quotes = [item.quote for item in extraction.evidence if item.field == name]
            if not any(_quotes_amount(quote, Decimal(value)) for quote in quotes):
                raise IntakeValidationError(f"{name} value must match a number in its evidence")


def _quotes_amount(quote: str, expected: Decimal) -> bool:
    scales = {
        "k": 1000,
        "thousand": 1000,
        "m": 1000000,
        "million": 1000000,
        "b": 1000000000,
        "billion": 1000000000,
    }
    for number, scale in re.findall(
        r"(?<![\d.,])(-?[0-9][0-9,]*(?:\.[0-9]+)?)\s*(thousand|million|billion|[kmb]\b)?",
        quote.lower(),
    ):
        if Decimal(number.replace(",", "")) * scales.get(scale, 1) == expected:
            return True
    return False
