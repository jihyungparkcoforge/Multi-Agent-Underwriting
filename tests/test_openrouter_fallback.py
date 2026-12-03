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


@pytest.mark.parametrize(
    ("args", "expected"),
    [
        pytest.param([], True, id="automatic"),
        pytest.param(["--no-fallback"], False, id="benchmark"),
        pytest.param(["--timeout"], False, id="failure-demonstration"),
    ],
)
def test_cli_configured_fallback_follows_run_mode(tmp_path, monkeypatch, args, expected):
    from underwriting.cli import parse_options

    config = tmp_path / "config.toml"
    config.write_text('pdf = "example.pdf"\ndate = 2026-12-01\n')
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    monkeypatch.delenv("OPENROUTER_MODEL", raising=False)

    assert parse_options(args, config).fallback is expected


@pytest.mark.asyncio
async def test_healthy_primary_completes_without_switching_provider():
    async def primary():
        return "primary result"

    async def unused_backup():
        raise AssertionError("A healthy primary must not contact OpenRouter")

    def unexpected_notice():
        raise AssertionError("A healthy primary must not announce a provider switch")

    stage = with_provider_fallback(primary, unused_backup, unexpected_notice)

    assert await stage() == "primary result"


@pytest.mark.asyncio
async def test_fallback_notifies_before_contacting_secondary():
    notices = []

    async def primary():
        raise GoogleAPIError(504, {"error": {"message": "Deadline expired"}})

    async def backup():
        return list(notices)

    stage = with_provider_fallback(primary, backup, lambda: notices.append("switch"))

    assert await stage() == ["switch"]
