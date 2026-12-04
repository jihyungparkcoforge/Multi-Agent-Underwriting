"""Record source-attributed disagreements about declared business operations."""

from collections.abc import Sequence
from typing import Literal

from langchain_core.tools import tool
from pydantic import BaseModel

from underwriting.intake.validation import FieldEvidence


class OperationsAgreement(BaseModel):
    document_id: str
    page: int
    application_quote: str
    website_id: str
    website_quote: str


class OperationsDiscrepancy(OperationsAgreement):
    activity: str
    application_affirms: bool


def _contains(text: str, quote: str) -> bool:
    return bool(quote.strip()) and " ".join(quote.split()) in " ".join(text.split())


def _citation_error(declarations, company_pages, company, state, citation: OperationsAgreement):
    if not any(
        e.document_id == citation.document_id
        and e.page == citation.page
        and _contains(e.quote, citation.application_quote)
        for e in declarations
    ):
        return "Quote the supplied application evidence and cite its document and page."
    text = company_pages.get(citation.website_id, "")
    if not all(s.casefold() in text.casefold() for s in (company, state)) or not _contains(
        text, citation.website_quote
    ):
        return "Read the matched company's website and quote its operations."
    return None


def agreement_tool(declarations, company_pages, company, state):
    @tool(args_schema=OperationsAgreement, response_format="content_and_artifact")
    def record_operations_agreement(**kwargs) -> tuple[str, OperationsAgreement | None]:
        """Confirm the declared operations with verbatim application and website citations."""
        citation = OperationsAgreement.model_validate(kwargs)
        error = _citation_error(declarations, company_pages, company, state, citation)
        return (error, None) if error else ("Agreement recorded.", citation)

    return record_operations_agreement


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
        finding = OperationsDiscrepancy(
            activity=activity,
            application_affirms=affirmed_by == "application",
            document_id=document_id,
            page=page,
            application_quote=application_quote,
            website_id=website_id,
            website_quote=website_quote,
        )

        error = _citation_error(declarations, company_pages, company, state, finding)
        return (error, None) if error else ("Discrepancy recorded.", finding)

    return record_operations_discrepancy
