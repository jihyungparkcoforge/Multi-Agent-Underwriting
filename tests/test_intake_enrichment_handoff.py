import json
from functools import partial
from pathlib import Path

import pytest
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage

from underwriting.enrichment import BusinessIdentity, EnrichmentResult
from underwriting.intake import pdf_intake_agent
from underwriting.intake.pdf import PdfDocument

ROOT = Path(__file__).resolve().parents[1]


class _IntakeModel(FakeMessagesListChatModel):
    # Script Gemini's response while the intake agent validates evidence against the real PDF.
    def bind_tools(self, tools, **kwargs):
        return self


@pytest.fixture
def intake():
    draft = json.loads((ROOT / "evaluation/office-services-intake.json").read_text())
    model = _IntakeModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[{"name": "validate_extraction", "args": draft, "id": "extract"}],
            ),
            AIMessage(content="Done"),
        ]
    )
    return partial(pdf_intake_agent, model=model)


@pytest.mark.asyncio
async def test_workflow_passes_validated_applicant_identity_to_enrichment(intake):
    from underwriting.workflow import run_intake_enrichment

    document = PdfDocument("application", (ROOT / "data/pdf/office-services.pdf").read_bytes())
    received: list[BusinessIdentity] = []

    # Observe the enrichment input at the stage boundary without contacting a search service.
    async def record_applicant(applicant: BusinessIdentity) -> EnrichmentResult:
        received.append(applicant)
        return EnrichmentResult(registry_records=())

    await run_intake_enrichment([document], intake=intake, enrichment=record_applicant)

    assert received == [BusinessIdentity("Example Office Services", "New York")]
