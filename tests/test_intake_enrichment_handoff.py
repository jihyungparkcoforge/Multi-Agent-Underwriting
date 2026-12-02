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


@pytest.fixture
def scoring_handoff(intake):
    from datetime import date

    from underwriting.enrichment import SourceRecord
    from underwriting.risk_scoring import risk_scoring_agent
    from underwriting.workflow import run_scoring_workflow

    # Replace registry HTTP and the model responses; evidence selection and scoring stay real.
    async def registry(applicant: BusinessIdentity) -> EnrichmentResult:
        return EnrichmentResult((SourceRecord("registry-ny-example-office-services", applicant),))

    model = FakeMessagesListChatModel(
        responses=[AIMessage(content='{"factor_codes":[],"reason":"No positive factors."}')]
    )
    document = PdfDocument("application", (ROOT / "data/pdf/office-services.pdf").read_bytes())
    return partial(
        run_scoring_workflow,
        [document],
        intake=intake,
        enrichment=registry,
        scoring=partial(risk_scoring_agent, model=model),
        as_of=date(2026, 12, 1),
    )


@pytest.mark.asyncio
async def test_scoring_receives_current_record_for_registered_company(scoring_handoff):
    result = await scoring_handoff(records_path=ROOT / "data/enrichment.json")

    assert result["risk_result"].source_id == "local-mock-A"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("change", "error"),
    [
        pytest.param({"history": None}, "history", id="missing-claim-ledger"),
        pytest.param({"observed_on": "2025-12-01"}, "current record", id="stale-record"),
        pytest.param(
            {"registry_source_id": "other-registry"}, "current record", id="other-business"
        ),
    ],
)
async def test_scoring_handoff_rejects_unusable_source(scoring_handoff, tmp_path, change, error):
    rows = json.loads((ROOT / "data/enrichment.json").read_text())
    rows[0].update(change)
    path = tmp_path / "records.json"
    path.write_text(json.dumps(rows))

    with pytest.raises(ValueError, match=error):
        await scoring_handoff(records_path=path)
