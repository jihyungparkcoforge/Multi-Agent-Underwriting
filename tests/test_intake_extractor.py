"""Real adapter contracts with only the Google SDK network method replaced."""

from contextlib import suppress
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest
import pytest_asyncio
from google.genai import types
from langchain_google_genai import ChatGoogleGenerativeAI

from underwriting.intake import IntakeValidationError, pdf_intake_agent, reject_extraction
from underwriting.intake.pdf import PdfDocument


@pytest_asyncio.fixture
async def client():
    # Keep LangChain message and tool conversion real; replace only the SDK network call.
    model = ChatGoogleGenerativeAI(model="gemini-4-neon", api_key="unit-test-key", max_retries=1)
    try:
        yield model
    finally:
        await model.aclose()


@pytest.fixture
def rejection():
    return types.GenerateContentResponse(
        candidates=[
            types.Candidate(
                content=types.Content(
                    parts=[
                        types.Part.from_function_call(
                            name="reject_extraction", args={"reason": "No application is visible."}
                        )
                    ]
                ),
                finish_reason=types.FinishReason.STOP,
            )
        ],
        usage_metadata=types.GenerateContentResponseUsageMetadata(
            prompt_token_count=100,
            candidates_token_count=40,
            thoughts_token_count=10,
        ),
    )


@pytest.fixture
def application():
    pdf = Path(__file__).resolve().parents[1] / "data/pdf/office-services.pdf"
    return PdfDocument("application", pdf.read_bytes())


@pytest.mark.asyncio
async def test_intake_agent_can_reject_without_submitting_a_draft(client, rejection, application):
    call = AsyncMock(return_value=rejection)
    with patch.object(client.async_client.models, "generate_content", new=call):
        with pytest.raises(IntakeValidationError, match="No application is visible"):
            await pdf_intake_agent([application], model=client)


@pytest.mark.asyncio
async def test_intake_agent_ends_after_direct_rejection(client, rejection, application):
    call = AsyncMock(return_value=rejection)

    with patch.object(client.async_client.models, "generate_content", new=call):
        with suppress(IntakeValidationError):
            await pdf_intake_agent([application], model=client)

    assert call.await_count == 1


@pytest.mark.asyncio
async def test_intake_agent_sends_original_pdf_to_gemini(client, rejection, application):
    call = AsyncMock(return_value=rejection)
    with patch.object(client.async_client.models, "generate_content", new=call):
        with suppress(IntakeValidationError):
            await pdf_intake_agent([application], model=client)

    parts = call.call_args.kwargs["contents"][-1].parts
    assert any(part.inline_data and part.inline_data.data == application.content for part in parts)


@pytest.mark.asyncio
@pytest.mark.parametrize("finish", [types.FinishReason.MAX_TOKENS, types.FinishReason.SAFETY])
async def test_intake_agent_rejects_incomplete_model_turn(client, rejection, application, finish):
    rejection.candidates[0].finish_reason = finish
    with patch.object(
        client.async_client.models, "generate_content", new=AsyncMock(return_value=rejection)
    ):
        with pytest.raises(IntakeValidationError, match="complete"):
            await pdf_intake_agent([application], model=client)


@pytest.mark.asyncio
async def test_intake_agent_propagates_provider_timeout(client, application):
    call = AsyncMock(side_effect=TimeoutError("simulated"))
    with patch.object(client.async_client.models, "generate_content", new=call):
        with pytest.raises(TimeoutError):
            await pdf_intake_agent([application], model=client)


@pytest.mark.asyncio
async def test_intake_agent_makes_one_provider_attempt_on_timeout(client, application):
    call = AsyncMock(side_effect=TimeoutError("simulated"))

    with patch.object(client.async_client.models, "generate_content", new=call):
        with suppress(TimeoutError):
            await pdf_intake_agent([application], model=client)

    assert call.await_count == 1


def test_reject_extraction_preserves_full_reason():
    reason = "The supporting schedule is unreadable. " * 20 + "The signature is also missing."

    assert reject_extraction.invoke({"reason": f"  {reason}  "}) == reason


def test_reject_extraction_requires_nonblank_reason():
    with pytest.raises(IntakeValidationError, match="reason"):
        reject_extraction.invoke({"reason": "   "})


def test_gemini_requires_api_key(monkeypatch):
    from underwriting.providers.gemini import create_chat_model

    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    with pytest.raises(SystemExit, match="GEMINI_API_KEY is required"):
        create_chat_model()
