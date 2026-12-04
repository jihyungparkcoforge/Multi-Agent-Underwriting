"""PDF intake contract tests; scripted outputs do not measure visual extraction quality."""

import base64
import json
from contextlib import suppress
from io import BytesIO
from pathlib import Path

import pytest
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from pydantic import Field
from pypdf import PdfReader, PdfWriter

from underwriting.intake import IntakeValidationError, pdf_intake_agent
from underwriting.intake.pdf import PdfDocument, PdfInputError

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
    "currency",
    "fiscal_year_start",
    "fiscal_year_end",
)


class ScriptedChat(FakeMessagesListChatModel):
    # Only Gemini is scripted; the real agent dispatches tools and receives validation feedback.
    calls: list[list[BaseMessage]] = Field(default_factory=list)

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.calls.append(list(messages))
        return super()._generate(messages, stop, run_manager, **kwargs)


@pytest.fixture
def unused_model():
    # Invalid PDFs must fail locally. Any attempt to contact the model fails this test.
    class UnexpectedChat(ScriptedChat):
        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            raise AssertionError("Intake called the model for invalid PDF input")

    return UnexpectedChat(responses=[])


def _draft(payload, call_id):
    return AIMessage(
        content="",
        tool_calls=[
            {"name": "validate_extraction", "args": payload, "id": call_id},
        ],
    )


def _scripted_drafts(first, corrected=None):
    return ScriptedChat(
        responses=[
            _draft(first, "initial"),
            _draft(corrected, "correction") if corrected is not None else AIMessage(content="Done"),
        ]
    )


@pytest.fixture
def document() -> PdfDocument:
    return PdfDocument("application", (ROOT / "data/pdf/office-services.pdf").read_bytes())


@pytest.fixture
def payload() -> dict:
    return json.loads((ROOT / "evaluation/office-services-intake.json").read_text())


def _fallback_turns(payload, final_reason):
    # Reproduce the Anthropic adapter's stop reasons while running the real validation tool.
    draft = _draft(payload, "initial")
    draft.response_metadata = {"finish_reason": "tool_use"}
    final = AIMessage(content="Done", response_metadata={"finish_reason": final_reason})
    return ScriptedChat(responses=[draft, final])


@pytest.mark.asyncio
async def test_pdf_intake_accepts_validated_fallback_tool_result(document, payload):
    model = _fallback_turns(payload, "end_turn")

    result = await pdf_intake_agent([document], model=model)

    assert result.fields["company_name"] == payload["fields"]["company_name"]


@pytest.mark.asyncio
async def test_pdf_intake_reports_truncated_fallback_turn(document, payload):
    model = _fallback_turns(payload, "max_tokens")

    with pytest.raises(IntakeValidationError, match="max_tokens"):
        await pdf_intake_agent([document], model=model)


@pytest.mark.asyncio
@pytest.mark.parametrize("field_name", FIELD_NAMES)
async def test_pdf_intake_returns_each_declared_field(document, payload, field_name):
    result = await pdf_intake_agent([document], model=_scripted_drafts(payload))

    assert result.fields[field_name] == payload["fields"][field_name]


@pytest.mark.asyncio
async def test_pdf_intake_sends_document_bytes_without_answer_metadata(document, payload):
    model = _scripted_drafts(payload)

    await pdf_intake_agent([document], model=model)

    assert model.calls[0][-1].content == [
        {"type": "text", "text": "Document ID: application"},
        {
            "type": "file",
            "mime_type": "application/pdf",
            "base64": base64.b64encode(document.content).decode("ascii"),
        },
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("attribute", "expected"),
    [("document_id", "application"), ("page", 1), ("quote", "USD 750,000.00")],
    ids=["source-document", "source-page", "source-quote"],
)
async def test_pdf_intake_preserves_revenue_evidence(document, payload, attribute, expected):
    result = await pdf_intake_agent([document], model=_scripted_drafts(payload))

    revenue = next(item for item in result.evidence if item.field == "annual_revenue")
    assert getattr(revenue, attribute) == expected


@pytest.fixture(params=["missing", "conflicting", "ambiguous", "unreadable"])
def unresolved_revenue(request, payload):
    payload["fields"]["annual_revenue"] = None
    payload["evidence"] = [e for e in payload["evidence"] if e["field"] != "annual_revenue"]
    payload["issues"] = [{"field": "annual_revenue", "code": request.param}]
    return payload


@pytest.mark.asyncio
async def test_pdf_intake_preserves_unresolved_value_as_null(document, unresolved_revenue):
    result = await pdf_intake_agent([document], model=_scripted_drafts(unresolved_revenue))

    assert result.fields["annual_revenue"] is None


@pytest.mark.asyncio
async def test_pdf_intake_preserves_unresolved_issue_code(document, unresolved_revenue):
    expected = unresolved_revenue["issues"][0]["code"]

    result = await pdf_intake_agent([document], model=_scripted_drafts(unresolved_revenue))

    assert result.issues[0].code == expected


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
        pytest.param("fiscal_year_end", "20250131", id="noncanonical-calendar-date"),
        pytest.param("company_name", "   ", id="blank-company"),
    ],
)
async def test_pdf_intake_rejects_invalid_field_values(document, payload, field_name, value):
    payload["fields"][field_name] = value

    with pytest.raises(IntakeValidationError, match=field_name):
        await pdf_intake_agent([document], model=_scripted_drafts(payload))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("key", "value"),
    [
        pytest.param("document_id", "unsubmitted", id="unknown-document"),
        pytest.param("page", 0, id="zero-page"),
        pytest.param("page", 2, id="page-outside-pdf"),
        pytest.param("page", True, id="boolean-page"),
        pytest.param("quote", "Invented company", id="quote-absent-from-page"),
        pytest.param("quote", "", id="empty-quote"),
        pytest.param("quote", "   ", id="whitespace-only-quote"),
        pytest.param("quote", "x" * 301, id="oversized-quote"),
        pytest.param("field", "case_id", id="unknown-field"),
    ],
)
async def test_pdf_intake_rejects_invalid_evidence(document, payload, key, value):
    payload["evidence"][0][key] = value

    with pytest.raises(IntakeValidationError, match="evidence"):
        await pdf_intake_agent([document], model=_scripted_drafts(payload))


@pytest.mark.asyncio
async def test_pdf_intake_requires_evidence_for_non_null_fields(document, payload):
    payload["evidence"] = [e for e in payload["evidence"] if e["field"] != "annual_revenue"]

    with pytest.raises(IntakeValidationError, match="annual_revenue"):
        await pdf_intake_agent([document], model=_scripted_drafts(payload))


@pytest.mark.asyncio
@pytest.mark.parametrize("field_name", FIELD_NAMES)
async def test_pdf_intake_requires_explicit_field_keys_even_when_unknown(
    document, payload, field_name
):
    del payload["fields"][field_name]

    with pytest.raises(IntakeValidationError, match=field_name):
        await pdf_intake_agent([document], model=_scripted_drafts(payload))


@pytest.mark.asyncio
async def test_pdf_intake_rejects_model_generated_case_identity(document, payload):
    payload["case_id"] = "invented"

    with pytest.raises(IntakeValidationError, match="case_id"):
        await pdf_intake_agent([document], model=_scripted_drafts(payload))


@pytest.mark.asyncio
@pytest.mark.parametrize("response", ["not json", "[]", "null"])
async def test_pdf_intake_rejects_free_text_without_tool_call(document, response):
    with pytest.raises(IntakeValidationError, match="without a validated extraction"):
        await pdf_intake_agent(
            [document], model=ScriptedChat(responses=[AIMessage(content=response)])
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "content",
    [
        pytest.param(b"", id="empty-file"),
        pytest.param(b"not a PDF", id="wrong-file-type"),
        pytest.param(b"%PDF-1.7\ntruncated", id="damaged-pdf"),
    ],
)
async def test_pdf_intake_rejects_unreadable_input_before_calling_model(content, unused_model):

    with pytest.raises(PdfInputError):
        await pdf_intake_agent([PdfDocument("application", content)], model=unused_model)


@pytest.mark.asyncio
async def test_pdf_intake_requires_at_least_one_document(unused_model):

    with pytest.raises(PdfInputError, match="document"):
        await pdf_intake_agent([], model=unused_model)


@pytest.mark.asyncio
@pytest.mark.parametrize("code", ["invented", "missing"])
async def test_pdf_intake_rejects_unknown_or_duplicate_issues(document, payload, code):
    issue = {"field": "annual_revenue", "code": code}
    payload["fields"]["annual_revenue"] = None
    payload["issues"] = [issue, issue]

    with pytest.raises(IntakeValidationError, match="issues"):
        await pdf_intake_agent([document], model=_scripted_drafts(payload))


@pytest.fixture
def supporting(document):
    # Give the supporting PDF a different printed revenue so both citations can be verified.
    writer = PdfWriter()
    page = writer.add_page(PdfReader(BytesIO(document.content)).pages[0])
    contents = page.get_contents()
    assert contents is not None
    contents.set_data(contents.get_data().replace(b"750,000.00", b"900,000.00"))
    page.replace_contents(contents)
    stream = BytesIO()
    writer.write(stream)
    return PdfDocument("supporting", stream.getvalue())


@pytest.mark.asyncio
async def test_pdf_intake_preserves_both_conflicting_source_entries(document, supporting, payload):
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

    result = await pdf_intake_agent([document, supporting], model=_scripted_drafts(payload))

    assert [e.document_id for e in result.evidence if e.field == "annual_revenue"] == [
        "application",
        "supporting",
    ]


@pytest.mark.asyncio
async def test_pdf_intake_rejects_duplicate_document_ids(document, unused_model):

    with pytest.raises(PdfInputError, match="document_id"):
        await pdf_intake_agent([document, document], model=unused_model)


def _blank_pdf(pages, *, encrypted=False):
    writer = PdfWriter()
    for _ in range(pages):
        writer.add_blank_page(width=612, height=792)
    if encrypted:
        writer.encrypt("test-password")
    stream = BytesIO()
    writer.write(stream)
    return stream.getvalue()


@pytest.fixture
def unsupported_document(request, document):
    if request.param == "too-many-bytes":
        content = document.content + b" " * (10 * 1024 * 1024)
    elif request.param == "too-many-pages":
        content = _blank_pdf(11)
    else:
        content = _blank_pdf(1, encrypted=True)
    return PdfDocument("application", content)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("unsupported_document", "reason"),
    [
        pytest.param("encrypted", "Encrypted documents", id="encrypted"),
        pytest.param("too-many-pages", "10 page limit", id="too-many-pages"),
        pytest.param("too-many-bytes", "10 MiB size limit", id="too-many-bytes"),
    ],
    indirect=["unsupported_document"],
)
async def test_pdf_intake_rejects_unsupported_documents_before_model(
    unsupported_document, reason, unused_model
):
    with pytest.raises(PdfInputError, match=reason):
        await pdf_intake_agent([unsupported_document], model=unused_model)


@pytest.mark.asyncio
async def test_pdf_intake_applies_page_limit_across_all_documents(unused_model):
    content = _blank_pdf(6)
    documents = [PdfDocument("one", content), PdfDocument("two", content)]

    with pytest.raises(PdfInputError, match="page"):
        await pdf_intake_agent(documents, model=unused_model)


@pytest.fixture
def correcting_model(payload):
    corrected = json.loads(json.dumps(payload))
    payload["fields"]["annual_revenue"] = "7500000.00"
    return _scripted_drafts(payload, corrected)


@pytest.mark.asyncio
async def test_pdf_intake_corrects_revenue_using_validator_feedback(document, correcting_model):
    result = await pdf_intake_agent([document], model=correcting_model)

    assert result.fields["annual_revenue"] == "750000.00"


@pytest.mark.asyncio
async def test_pdf_intake_sends_revenue_validation_error_to_model(document, correcting_model):
    await pdf_intake_agent([document], model=correcting_model)

    feedback = correcting_model.calls[1][-1]
    assert isinstance(feedback, ToolMessage) and "annual_revenue" in feedback.text


@pytest.fixture
def uncorrected_model(payload):
    payload["fields"]["annual_revenue"] = "875.00"
    return _scripted_drafts(payload, payload)


@pytest.mark.asyncio
async def test_pdf_intake_rejects_after_one_unsuccessful_correction(document, uncorrected_model):
    with pytest.raises(IntakeValidationError, match="annual_revenue"):
        await pdf_intake_agent([document], model=uncorrected_model)


@pytest.mark.asyncio
async def test_pdf_intake_stops_after_two_invalid_drafts(document, uncorrected_model):
    with suppress(IntakeValidationError):
        await pdf_intake_agent([document], model=uncorrected_model)

    assert len(uncorrected_model.calls) == 2


@pytest.mark.asyncio
async def test_pdf_intake_rejects_model_supplied_source_pages(document, payload):
    payload["pages"] = {"application": "invented source text"}

    with pytest.raises(IntakeValidationError, match="pages"):
        await pdf_intake_agent([document], model=_scripted_drafts(payload))


@pytest.mark.asyncio
async def test_pdf_intake_can_reject_after_reading_validator_feedback(document, payload):
    payload["fields"]["annual_revenue"] = "875.00"
    model = ScriptedChat(
        responses=[
            _draft(payload, "initial"),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "reject_extraction",
                        "args": {"reason": "The discrepancy cannot be resolved from these pages."},
                        "id": "stop",
                    }
                ],
            ),
        ]
    )

    with pytest.raises(IntakeValidationError, match="discrepancy cannot be resolved"):
        await pdf_intake_agent([document], model=model)


@pytest.mark.asyncio
async def test_pdf_intake_rejects_simultaneous_validation_and_rejection(document, payload):
    reply = _draft(payload, "validate")
    reply.tool_calls.append(
        {"name": "reject_extraction", "args": {"reason": "Unreadable"}, "id": "reject"}
    )
    model = ScriptedChat(responses=[reply])

    with pytest.raises(IntakeValidationError, match="validate and reject"):
        await pdf_intake_agent([document], model=model)


@pytest.mark.asyncio
async def test_pdf_intake_shows_model_successful_validation(document, payload):
    model = _scripted_drafts(payload)

    await pdf_intake_agent([document], model=model)

    assert model.calls[1][-1].text == "Extraction validated."


@pytest.mark.asyncio
async def test_pdf_intake_rejects_draft_without_any_supported_declaration(document, payload):
    payload["fields"] = dict.fromkeys(FIELD_NAMES)
    payload["issues"] = [{"field": name, "code": "missing"} for name in FIELD_NAMES]
    payload["evidence"] = []

    with pytest.raises(IntakeValidationError, match="no supported declarations"):
        await pdf_intake_agent([document], model=_scripted_drafts(payload))


@pytest.mark.asyncio
async def test_intake_rejects_reported_value_marked_unresolved(document, payload):
    payload["issues"].append({"field": "annual_revenue", "code": "ambiguous"})

    with pytest.raises(IntakeValidationError, match="annual_revenue must be null when unresolved"):
        await pdf_intake_agent([document], model=_scripted_drafts(payload))


@pytest.mark.asyncio
async def test_intake_requires_explanation_for_unknown_revenue(document, payload):
    payload["fields"]["annual_revenue"] = None

    with pytest.raises(IntakeValidationError, match="annual_revenue requires an unresolved issue"):
        await pdf_intake_agent([document], model=_scripted_drafts(payload))


@pytest.mark.asyncio
async def test_intake_rejects_whitespace_summary(document, payload):
    payload["business_summary"] = "  "

    with pytest.raises(IntakeValidationError, match="business_summary must not be blank"):
        await pdf_intake_agent([document], model=_scripted_drafts(payload))


@pytest.mark.asyncio
async def test_intake_rejects_pdf_with_no_pages(unused_model):
    document = PdfDocument("application", _blank_pdf(0))

    with pytest.raises(PdfInputError, match="at least one page"):
        await pdf_intake_agent([document], model=unused_model)


@pytest.fixture
def document_with_logo(document):
    from typing import cast

    from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject, NumberObject

    writer = PdfWriter(clone_from=BytesIO(document.content))
    image = DecodedStreamObject()
    image.set_data(b"\x00")
    image.update(
        {
            NameObject("/Subtype"): NameObject("/Image"),
            NameObject("/Width"): NumberObject(1),
            NameObject("/Height"): NumberObject(1),
            NameObject("/ColorSpace"): NameObject("/DeviceGray"),
            NameObject("/BitsPerComponent"): NumberObject(8),
        }
    )
    resources = cast(DictionaryObject, writer.pages[0]["/Resources"])
    resources[NameObject("/XObject")] = DictionaryObject(
        {NameObject("/Logo"): writer._add_object(image)}
    )
    buf = BytesIO()
    writer.write(buf)

    return PdfDocument(document.document_id, buf.getvalue())


def test_document_with_logo_preserves_text_for_citation_checks(document_with_logo):
    from underwriting.intake.pdf import validate_documents

    pages = validate_documents([document_with_logo])

    assert "Example Office Services" in pages[document_with_logo.document_id, 1]


@pytest.mark.asyncio
async def test_intake_rejects_unmatched_citation_on_page_with_logo(document_with_logo, payload):
    payload["evidence"][0]["quote"] = "A declaration not present in this PDF."

    with pytest.raises(IntakeValidationError, match="not found on cited page"):
        await pdf_intake_agent([document_with_logo], model=_scripted_drafts(payload))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("key", "value"),
    [
        pytest.param("company_name", "Example Repair Shop", id="different-company"),
        pytest.param("state", "New Jersey", id="different-state"),
    ],
)
async def test_intake_rejects_identity_that_disagrees_with_citation(document, payload, key, value):
    payload["fields"][key] = value

    with pytest.raises(IntakeValidationError, match=key):
        await pdf_intake_agent([document], model=_scripted_drafts(payload))
