"""PDF intake contract tests; scripted outputs do not measure visual extraction quality."""

import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import pytest

from underwriting.intake import IntakeValidationError
from underwriting.pdf_intake import PdfDocument, PdfInputError, pdf_intake_agent

ROOT = Path(__file__).resolve().parents[1]
FIELD_NAMES = (
    "company_name",
    "company_description",
    "state",
    "lob",
    "annual_revenue",
    "number_of_employees",
    "total_payroll",
    "number_of_vehicles",
    "building_construction",
    "net_income",
    "currency",
    "fiscal_year_start",
    "fiscal_year_end",
)


@dataclass
class ScriptedPdfModel:
    # Replace only the remote model; PDF validation and response validation stay real.
    # The fixture answers are scripted at this boundary, never passed as model input.
    response: str
    calls: list[tuple[PdfDocument, ...]] = field(default_factory=list)

    async def complete(self, documents: Sequence[PdfDocument]) -> str:
        self.calls.append(tuple(documents))
        return self.response


@pytest.fixture
def document() -> PdfDocument:
    return PdfDocument("application", (ROOT / "data/mock/pdf/office-services.pdf").read_bytes())


@pytest.fixture
def payload() -> dict:
    return json.loads((ROOT / "evaluation/mock/intake/office-services.json").read_text())


@pytest.mark.asyncio
@pytest.mark.parametrize("field_name", FIELD_NAMES)
async def test_pdf_intake_returns_each_declared_field(document, payload, field_name):
    result = await pdf_intake_agent([document], model=ScriptedPdfModel(json.dumps(payload)))

    assert result.fields[field_name] == payload["fields"][field_name]


@pytest.mark.asyncio
async def test_pdf_intake_sends_document_bytes_without_answer_metadata(document, payload):
    model = ScriptedPdfModel(json.dumps(payload))

    await pdf_intake_agent([document], model=model)

    assert model.calls == [(document,)]


@pytest.mark.asyncio
async def test_pdf_intake_keeps_field_source_reference(document, payload):
    result = await pdf_intake_agent([document], model=ScriptedPdfModel(json.dumps(payload)))

    revenue = next(item for item in result.evidence if item.field == "annual_revenue")
    assert revenue.document_id == "application"
    assert revenue.page == 1
    assert revenue.quote == "USD 750,000.00"


@pytest.mark.asyncio
@pytest.mark.parametrize("code", ["missing", "conflicting", "ambiguous", "unreadable"])
async def test_pdf_intake_preserves_unresolved_value_as_null(document, payload, code):
    payload["fields"]["net_income"] = None
    payload["evidence"] = [e for e in payload["evidence"] if e["field"] != "net_income"]
    payload["issues"] = [{"field": "net_income", "code": code}]

    result = await pdf_intake_agent([document], model=ScriptedPdfModel(json.dumps(payload)))

    assert result.fields["net_income"] is None
    assert result.issues[0].code == code


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("field_name", "value"),
    [
        pytest.param("number_of_employees", True, id="boolean-count"),
        pytest.param("number_of_vehicles", -1, id="negative-count"),
        pytest.param("annual_revenue", 750000.0, id="float-money"),
        pytest.param("annual_revenue", "NaN", id="nonfinite-money"),
        pytest.param("annual_revenue", "-1.00", id="negative-revenue"),
        pytest.param("fiscal_year_end", "2025-02-30", id="invalid-calendar-date"),
        pytest.param("company_name", "   ", id="blank-company"),
    ],
)
async def test_pdf_intake_rejects_invalid_field_values(document, payload, field_name, value):
    payload["fields"][field_name] = value

    with pytest.raises(IntakeValidationError, match=field_name):
        await pdf_intake_agent([document], model=ScriptedPdfModel(json.dumps(payload)))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("key", "value"),
    [
        pytest.param("document_id", "unsubmitted", id="unknown-document"),
        pytest.param("page", 0, id="zero-page"),
        pytest.param("page", 2, id="page-outside-pdf"),
        pytest.param("page", True, id="boolean-page"),
        pytest.param("quote", "", id="empty-quote"),
        pytest.param("quote", "x" * 301, id="oversized-quote"),
        pytest.param("field", "case_id", id="unknown-field"),
    ],
)
async def test_pdf_intake_rejects_invalid_evidence(document, payload, key, value):
    payload["evidence"][0][key] = value

    with pytest.raises(IntakeValidationError, match="evidence"):
        await pdf_intake_agent([document], model=ScriptedPdfModel(json.dumps(payload)))


@pytest.mark.asyncio
async def test_pdf_intake_requires_evidence_for_non_null_fields(document, payload):
    payload["evidence"] = [e for e in payload["evidence"] if e["field"] != "annual_revenue"]

    with pytest.raises(IntakeValidationError, match="annual_revenue"):
        await pdf_intake_agent([document], model=ScriptedPdfModel(json.dumps(payload)))


@pytest.mark.asyncio
@pytest.mark.parametrize("field_name", FIELD_NAMES)
async def test_pdf_intake_requires_explicit_field_keys_even_when_unknown(
    document, payload, field_name
):
    del payload["fields"][field_name]

    with pytest.raises(IntakeValidationError, match=field_name):
        await pdf_intake_agent([document], model=ScriptedPdfModel(json.dumps(payload)))


@pytest.mark.asyncio
async def test_pdf_intake_rejects_model_generated_case_identity(document, payload):
    payload["case_id"] = "invented"

    with pytest.raises(IntakeValidationError, match="case_id"):
        await pdf_intake_agent([document], model=ScriptedPdfModel(json.dumps(payload)))


@pytest.mark.asyncio
@pytest.mark.parametrize("response", ["not json", "[]", "null"])
async def test_pdf_intake_requires_a_json_object_response(document, response):
    with pytest.raises(IntakeValidationError, match="JSON object"):
        await pdf_intake_agent([document], model=ScriptedPdfModel(response))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "content",
    [
        pytest.param(b"", id="empty-file"),
        pytest.param(b"not a PDF", id="wrong-file-type"),
        pytest.param(b"%PDF-1.7\ntruncated", id="damaged-pdf"),
    ],
)
async def test_pdf_intake_rejects_unreadable_input_before_calling_model(content, payload):
    model = ScriptedPdfModel(json.dumps(payload))

    with pytest.raises(PdfInputError):
        await pdf_intake_agent([PdfDocument("application", content)], model=model)

    assert model.calls == []


@pytest.mark.asyncio
async def test_pdf_intake_requires_at_least_one_document(payload):
    model = ScriptedPdfModel(json.dumps(payload))

    with pytest.raises(PdfInputError, match="document"):
        await pdf_intake_agent([], model=model)

    assert model.calls == []


@pytest.mark.asyncio
async def test_pdf_intake_accepts_signed_net_income(document, payload):
    payload["fields"]["net_income"] = "-90000.00"
    # A scripted alternative declaration tests numeric validation, not this PDF's truth.
    result = await pdf_intake_agent([document], model=ScriptedPdfModel(json.dumps(payload)))

    assert result.fields["net_income"] == "-90000.00"


@pytest.mark.asyncio
@pytest.mark.parametrize("code", ["invented", "missing"])
async def test_pdf_intake_rejects_unknown_or_duplicate_issues(document, payload, code):
    issue = {"field": "net_income", "code": code}
    payload["fields"]["net_income"] = None
    payload["issues"] = [issue, issue]

    with pytest.raises(IntakeValidationError, match="issues"):
        await pdf_intake_agent([document], model=ScriptedPdfModel(json.dumps(payload)))


@pytest.mark.asyncio
async def test_pdf_intake_preserves_both_conflicting_source_entries(document, payload):
    payload["fields"]["annual_revenue"] = None
    payload["issues"] = [{"field": "annual_revenue", "code": "conflicting"}]
    payload["evidence"].append(
        {
            "field": "annual_revenue",
            "document_id": "supporting",
            "page": 1,
            "quote": "USD 900,000.00",
        }
    )
    # Reuse bytes only to exercise document references; this is not a live conflict fixture.
    supporting = PdfDocument("supporting", document.content)

    result = await pdf_intake_agent(
        [document, supporting], model=ScriptedPdfModel(json.dumps(payload))
    )

    assert [e.document_id for e in result.evidence if e.field == "annual_revenue"] == [
        "application",
        "supporting",
    ]


@pytest.mark.asyncio
async def test_pdf_intake_rejects_duplicate_document_ids(document, payload):
    model = ScriptedPdfModel(json.dumps(payload))

    with pytest.raises(PdfInputError, match="document_id"):
        await pdf_intake_agent([document, document], model=model)

    assert model.calls == []


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["encrypted", "too-many-pages", "too-many-bytes"])
async def test_pdf_intake_rejects_unsupported_documents_before_model(document, payload, kind):
    from io import BytesIO

    from pypdf import PdfWriter

    # Generate genuine PDFs to exercise parsing; only the external model is fake.
    writer = PdfWriter()
    for _ in range(11 if kind == "too-many-pages" else 1):
        writer.add_blank_page(width=612, height=792)
    if kind == "encrypted":
        writer.encrypt("test-password")
    stream = BytesIO()
    writer.write(stream)
    content = stream.getvalue()
    if kind == "too-many-bytes":
        content = document.content + b" " * (10 * 1024 * 1024)
    model = ScriptedPdfModel(json.dumps(payload))

    with pytest.raises(PdfInputError):
        await pdf_intake_agent([PdfDocument("application", content)], model=model)

    assert model.calls == []


@pytest.mark.asyncio
async def test_pdf_intake_applies_page_limit_across_all_documents(payload):
    from io import BytesIO

    from pypdf import PdfWriter

    writer = PdfWriter()
    for _ in range(6):
        writer.add_blank_page(width=612, height=792)
    stream = BytesIO()
    writer.write(stream)
    model = ScriptedPdfModel(json.dumps(payload))
    documents = [PdfDocument(name, stream.getvalue()) for name in ("one", "two")]

    with pytest.raises(PdfInputError, match="page"):
        await pdf_intake_agent(documents, model=model)

    assert model.calls == []
