"""Standalone PDF intake with source-reference validation."""

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from io import BytesIO
from types import MappingProxyType
from typing import Literal, Protocol

from pydantic import ValidationError
from pypdf import PdfReader
from pypdf.errors import PyPdfError

from underwriting.intake import IntakeValidationError
from underwriting.pdf_schema import Extraction


@dataclass(frozen=True)
class PdfDocument:
    document_id: str
    content: bytes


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


class PdfIntakeModel(Protocol):
    """External model boundary receiving documents, never evaluator answers."""

    async def complete(self, documents: Sequence[PdfDocument]) -> str: ...


class PdfInputError(ValueError):
    """Submitted documents cannot be processed safely as PDF input."""


async def pdf_intake_agent(
    documents: Sequence[PdfDocument], *, model: PdfIntakeModel
) -> PdfIntakeResult:
    """Validate PDFs and extract evidence-linked declarations through the model."""
    page_counts = _validate_documents(documents)
    response = await model.complete(tuple(documents))
    try:
        payload = json.loads(response)
        if not isinstance(payload, dict):
            raise IntakeValidationError("Response must be a JSON object")
        extraction = Extraction.model_validate(payload)
    except json.JSONDecodeError as error:
        raise IntakeValidationError("Response must be a JSON object") from error
    except ValidationError as error:
        raise IntakeValidationError(str(error)) from error
    fields = extraction.fields.model_dump()
    _validate_references(extraction, page_counts, fields)
    return PdfIntakeResult(
        fields=MappingProxyType(fields),
        evidence=tuple(FieldEvidence(**item.model_dump()) for item in extraction.evidence),
        business_summary=extraction.business_summary,
        issues=tuple(FieldIssue(**item.model_dump()) for item in extraction.issues),
        reason=extraction.reason,
    )


def _validate_documents(documents: Sequence[PdfDocument]) -> dict[str, int]:
    if not documents:
        raise PdfInputError("At least one document is required")
    if sum(len(document.content) for document in documents) > 10 * 1024 * 1024:
        raise PdfInputError("Submitted PDFs exceed the 10 MiB size limit")
    page_counts: dict[str, int] = {}
    for document in documents:
        if not document.document_id.strip() or document.document_id in page_counts:
            raise PdfInputError("document_id must be nonempty and unique")
        try:
            reader = PdfReader(BytesIO(document.content), strict=True)
            if reader.is_encrypted:
                raise PdfInputError("Encrypted documents are not supported")
            count = len(reader.pages)
            if count < 1:
                raise PdfInputError("document must contain at least one page")
            page_counts[document.document_id] = count
            if sum(page_counts.values()) > 10:
                raise PdfInputError("Submitted PDFs exceed the 10 page limit")
        except PdfInputError:
            raise
        except (PyPdfError, ValueError, OSError) as error:
            raise PdfInputError("Unreadable PDF document") from error
    return page_counts


def _validate_references(
    extraction: Extraction, page_counts: Mapping[str, int], fields: Mapping[str, object]
) -> None:
    for item in extraction.evidence:
        if item.document_id not in page_counts or item.page > page_counts[item.document_id]:
            raise IntakeValidationError("evidence references an unsubmitted document or page")
        if not item.quote.strip():
            raise IntakeValidationError("evidence quote must not be blank")
    issue_keys = [(item.field, item.code) for item in extraction.issues]
    if len(issue_keys) != len(set(issue_keys)):
        raise IntakeValidationError("issues contains duplicates")
    covered = {item.field for item in extraction.evidence}
    unresolved = {item.field for item in extraction.issues}
    for name, value in fields.items():
        if value is not None and name not in covered:
            raise IntakeValidationError(f"{name} requires evidence")
        if value is None and name not in unresolved:
            raise IntakeValidationError(f"{name} requires an unresolved issue")
