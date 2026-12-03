"""Read submitted PDFs and package the original files for multimodal intake."""

import base64
from collections.abc import Sequence
from dataclasses import dataclass
from io import BytesIO

from langchain_core.messages import HumanMessage
from pypdf import PdfReader
from pypdf.errors import PyPdfError


@dataclass(frozen=True)
class PdfDocument:
    document_id: str
    content: bytes


class PdfInputError(ValueError):
    """Submitted documents cannot be processed safely as PDF input."""


def validate_documents(documents: Sequence[PdfDocument]) -> dict[tuple[str, int], str]:
    if not documents:
        raise PdfInputError("At least one document is required")
    if sum(len(document.content) for document in documents) > 10 * 1024 * 1024:
        raise PdfInputError("Submitted PDFs exceed the 10 MiB size limit")

    pages: dict[tuple[str, int], str] = {}
    for document in documents:
        if not document.document_id.strip() or (document.document_id, 1) in pages:
            raise PdfInputError("document_id must be nonempty and unique")
        try:
            reader = PdfReader(BytesIO(document.content), strict=True)
            if reader.is_encrypted:
                raise PdfInputError("Encrypted documents are not supported")
            count = len(reader.pages)
            if count < 1:
                raise PdfInputError("document must contain at least one page")
            if len(pages) + count > 10:
                raise PdfInputError("Submitted PDFs exceed the 10 page limit")

            for number, page in enumerate(reader.pages, start=1):
                # Embedded images may contain declarations absent from the PDF text layer.
                text = "" if page.images.keys() else " ".join((page.extract_text() or "").split())
                pages[document.document_id, number] = text
        except PdfInputError:
            raise
        except (PyPdfError, ValueError, OSError) as error:
            raise PdfInputError("Unreadable PDF document") from error
    return pages


def build_application_message(documents: Sequence[PdfDocument]) -> HumanMessage:
    contents: list[str | dict[str, str]] = []
    for document in documents:
        contents.extend(
            [
                {"type": "text", "text": f"Document ID: {document.document_id}"},
                {
                    "type": "file",
                    "mime_type": "application/pdf",
                    "base64": base64.b64encode(document.content).decode("ascii"),
                },
            ]
        )
    return HumanMessage(content=contents)
