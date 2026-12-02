"""Real adapter contracts with only the Google SDK network method replaced."""

from unittest.mock import AsyncMock, patch

import pytest
from google import genai
from google.genai import types

from underwriting.gemini import GeminiPdfModel
from underwriting.pdf_intake import PdfDocument


@pytest.fixture
def client():
    # Use a real SDK client with a dummy key; patch its async network method below.
    with genai.Client(api_key="unit-test-key") as sdk:
        yield sdk


@pytest.fixture
def reply():
    return types.GenerateContentResponse(
        candidates=[
            types.Candidate(
                content=types.Content(parts=[types.Part(text='{"fields": {}}')]),
                finish_reason=types.FinishReason.STOP,
            )
        ],
        usage_metadata=types.GenerateContentResponseUsageMetadata(
            prompt_token_count=100,
            candidates_token_count=40,
            thoughts_token_count=10,
        ),
    )


@pytest.mark.asyncio
async def test_gemini_returns_response_text(client, reply):
    model = GeminiPdfModel(client)
    with patch.object(client.aio.models, "generate_content", new=AsyncMock(return_value=reply)):
        result = await model.complete([PdfDocument("application", b"pdf-bytes")])
    assert result == '{"fields": {}}'


@pytest.mark.asyncio
async def test_gemini_sends_pdf_bytes_and_document_id(client, reply):
    model = GeminiPdfModel(client)
    call = AsyncMock(return_value=reply)
    with patch.object(client.aio.models, "generate_content", new=call):
        await model.complete([PdfDocument("application", b"pdf-bytes")])
    contents = call.call_args.kwargs["contents"]
    assert any(part.inline_data and part.inline_data.data == b"pdf-bytes" for part in contents)
    assert any(part.text and "application" in part.text for part in contents)


@pytest.mark.asyncio
async def test_gemini_requests_json_schema(client, reply):
    call = AsyncMock(return_value=reply)
    with patch.object(client.aio.models, "generate_content", new=call):
        await GeminiPdfModel(client).complete([PdfDocument("application", b"pdf")])
    config = call.call_args.kwargs["config"]
    assert config.response_mime_type == "application/json"
    assert config.response_json_schema["properties"]["fields"]


@pytest.mark.asyncio
async def test_gemini_records_actual_usage(client, reply):
    model = GeminiPdfModel(client)
    with patch.object(client.aio.models, "generate_content", new=AsyncMock(return_value=reply)):
        await model.complete([PdfDocument("application", b"pdf")])
    usage = model.calls[0].usage
    assert usage is not None
    assert usage["prompt_token_count"] == 100


@pytest.mark.asyncio
async def test_gemini_preserves_unknown_usage(client, reply):
    reply.usage_metadata = None
    model = GeminiPdfModel(client)
    with patch.object(client.aio.models, "generate_content", new=AsyncMock(return_value=reply)):
        await model.complete([PdfDocument("application", b"pdf")])
    assert model.calls[0].usage is None


@pytest.mark.asyncio
@pytest.mark.parametrize("finish", [types.FinishReason.MAX_TOKENS, types.FinishReason.SAFETY])
async def test_gemini_rejects_incomplete_output(client, reply, finish):
    reply.candidates[0].finish_reason = finish
    with patch.object(client.aio.models, "generate_content", new=AsyncMock(return_value=reply)):
        with pytest.raises(ValueError, match="complete"):
            await GeminiPdfModel(client).complete([PdfDocument("application", b"pdf")])


@pytest.mark.asyncio
async def test_gemini_records_timeout_without_retrying(client):
    model = GeminiPdfModel(client)
    call = AsyncMock(side_effect=TimeoutError("simulated"))
    with patch.object(client.aio.models, "generate_content", new=call):
        with pytest.raises(TimeoutError):
            await model.complete([PdfDocument("application", b"pdf")])
    assert call.await_count == 1
    assert model.calls[0].status == "error"
