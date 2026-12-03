import pytest
from langchain_google_genai.chat_models import GoogleAPIError

from underwriting.providers.fallback import with_provider_fallback


@pytest.mark.asyncio
async def test_gemini_504_calls_backup_with_original_input():
    # Reproduce the exception class observed in the failed live intake span.
    async def primary(value):
        raise GoogleAPIError(504, {"error": {"message": "Deadline expired"}})

    async def backup(value):
        return value

    stage = with_provider_fallback(primary, backup, lambda: None)

    assert await stage("application") == "application"


@pytest.mark.asyncio
async def test_validation_failure_preserves_original_error():
    async def primary():
        raise ValueError("Missing evidence")

    async def unused_backup():
        raise AssertionError("Validation must not trigger a provider switch")

    stage = with_provider_fallback(primary, unused_backup, lambda: None)

    with pytest.raises(ValueError, match="Missing evidence"):
        await stage()
