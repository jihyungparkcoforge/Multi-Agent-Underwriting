import json
from contextlib import asynccontextmanager
from datetime import date

import pytest
import pytest_asyncio
from anthropic import APIStatusError, APITimeoutError
from httpx2 import Request, Response
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_google_genai.chat_models import GoogleAPIError

from underwriting import cli
from underwriting.case_memory import CaseRun
from underwriting.intake.pdf import PdfDocument
from underwriting.providers.fallback import openrouter_model, with_provider_fallback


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
async def test_fallback_logs_primary_http_status_before_contacting_secondary(caplog):

    async def primary():
        raise GoogleAPIError(504, {"error": {"message": "Deadline expired"}})

    async def backup():
        return caplog.text

    stage = with_provider_fallback(primary, backup, lambda: None)

    assert "HTTP 504" in await stage()


def _status_failure(status):
    # Raise the same SDK exception a Foundry HTTP response would produce.
    async def fail():
        request = Request("POST", "https://foundry.test/messages")
        response = Response(status, request=request)
        raise APIStatusError("Provider rejected request", response=response, body=None)

    return fail


async def _available_backup():
    return "recovered"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "status", [408, 429, 500, 503], ids=["timeout", "rate-limit", "500", "503"]
)
async def test_foundry_transient_status_recovers_with_backup(status):
    stage = with_provider_fallback(_status_failure(status), _available_backup, lambda: None)

    result = await stage()

    assert result == "recovered"


@pytest.mark.asyncio
async def test_foundry_unauthorized_propagates_original_status():
    stage = with_provider_fallback(_status_failure(401), _available_backup, lambda: None)

    with pytest.raises(APIStatusError, check=lambda error: error.status_code == 401):
        await stage()


@pytest.mark.asyncio
async def test_openrouter_requires_api_key(monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)

    with pytest.raises(SystemExit, match="OPENROUTER_API_KEY"):
        async with openrouter_model():
            pass


@pytest.mark.asyncio
async def test_openrouter_constructs_configured_model(monkeypatch):
    # Construct the real adapter with a dummy key; no request is sent.
    monkeypatch.setenv("OPENROUTER_API_KEY", "unit-test-key")
    monkeypatch.setenv("OPENROUTER_MODEL", "test/secondary")

    async with openrouter_model() as model:
        configured_model = model.model

    assert configured_model == "test/secondary"


class _UnavailableModel(FakeMessagesListChatModel):
    # Let the real intake agent bind tools, then time out at the model boundary.
    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        raise APITimeoutError(request=Request("POST", "https://model.test/messages"))


@pytest_asyncio.fixture
async def failed_intake_providers(tmp_path, monkeypatch, capsys):
    # Keep both SDK failures offline while exercising the real graph and SQLite referral.
    @asynccontextmanager
    async def unavailable_backup():
        yield _UnavailableModel(responses=[])

    monkeypatch.setattr(cli, "openrouter_model", unavailable_backup)
    monkeypatch.setenv("OPENROUTER_MODEL", "test/secondary")
    monkeypatch.setenv("MOCK_WEB_URL", "https://registry.invalid")
    monkeypatch.setenv("LANGSMITH_TRACING", "false")
    options = cli.Options("example-repair-shop.pdf", date(2026, 12, 1), False, fallback=True)
    document = PdfDocument("application", (cli.ROOT / "data/pdf" / options.pdf).read_bytes())
    case = CaseRun(path=tmp_path / "cases.sqlite3")
    primary = _UnavailableModel(responses=[])
    switches = []

    result = await cli._execute(options, document, case, primary, primary, switches)
    cli._write_report(case, options, result, tuple(switches))
    return case, capsys.readouterr().err


def test_cli_announces_intake_provider_switch(failed_intake_providers):
    _, stderr = failed_intake_providers

    assert "FALLBACK  intake  OpenRouter · test/secondary" in stderr


def test_cli_report_records_failed_over_stage(failed_intake_providers):
    case, _ = failed_intake_providers
    report = case.path.parent / "recommendation-handoff"
    payload = json.loads(next(report.glob("*.json")).read_text())

    assert payload["fallback_stages"] == ["intake"]


def test_cli_backup_timeout_creates_open_review_ticket(failed_intake_providers):
    case, _ = failed_intake_providers
    with case.connection() as db:
        rows = db.execute("SELECT status, reason FROM review_tickets").fetchall()

    assert rows == [
        (
            "open",
            "intake: Primary failed (APITimeoutError). OpenRouter request failed (APITimeoutError)",
        )
    ]
