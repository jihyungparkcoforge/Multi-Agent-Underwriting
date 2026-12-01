"""PDF intake contract; implementation follows its standalone red-stage commit."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal, Protocol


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
    raise NotImplementedError("PDF intake is not implemented")
