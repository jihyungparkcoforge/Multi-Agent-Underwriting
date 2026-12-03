"""Record source-attributed disagreements about declared business operations."""

from collections.abc import Sequence
from typing import Literal

from langchain_core.tools import tool
from pydantic import BaseModel

from underwriting.intake.validation import FieldEvidence


class OperationsDiscrepancy(BaseModel):
    activity: str
    application_affirms: bool
    document_id: str
    page: int
    application_quote: str
    website_id: str
    website_quote: str


def _contains(text: str, quote: str) -> bool:
    return bool(quote.strip()) and " ".join(quote.split()) in " ".join(text.split())


def discrepancy_tool(
    declarations: Sequence[FieldEvidence], company_pages: dict[str, str], company: str, state: str
):
    @tool(response_format="content_and_artifact")
    def record_operations_discrepancy(
        activity: str,
        affirmed_by: Literal["application", "website"],
        document_id: str,
        page: int,
        application_quote: str,
        website_id: str,
        website_quote: str,
    ) -> tuple[str, OperationsDiscrepancy | None]:
        """Record opposite claims about one activity. Cite verbatim quotes from both sources."""
        cited = any(
            e.document_id == document_id
            and e.page == page
            and _contains(e.quote, application_quote)
            for e in declarations
        )
        if not cited:
            return "Quote the supplied application evidence and cite its document and page.", None

        text = company_pages.get(website_id, "")
        if not all(s.casefold() in text.casefold() for s in (company, state)) or not _contains(
            text, website_quote
        ):
            return "Read the matched company's website and quote its opposing claim.", None

        return "Discrepancy recorded.", OperationsDiscrepancy(
            activity=activity,
            application_affirms=affirmed_by == "application",
            document_id=document_id,
            page=page,
            application_quote=application_quote,
            website_id=website_id,
            website_quote=website_quote,
        )

    return record_operations_discrepancy
