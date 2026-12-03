import pytest

from underwriting.providers.foundry import reasoning_model


@pytest.fixture
def deployment(monkeypatch):
    # Dummy deployment settings exercise client construction without making API calls.
    monkeypatch.setenv("ANTHROPIC_FOUNDRY_RESOURCE", "test-insurer")
    monkeypatch.setenv("ANTHROPIC_FOUNDRY_API_KEY", "unit-test-key")
    monkeypatch.setenv("FOUNDRY_MODEL", "underwriting-claude")


@pytest.mark.asyncio
async def test_reasoning_model_uses_configured_foundry_deployment(deployment):
    async with reasoning_model() as model:
        assert model.model == "underwriting-claude"


@pytest.mark.asyncio
async def test_reasoning_model_targets_foundry_resource(deployment):
    async with reasoning_model() as model:
        host = model.async_client.base_url.host if model.async_client else None

    assert host == "test-insurer.services.ai.azure.com"


@pytest.mark.asyncio
async def test_reasoning_model_requests_readable_thinking_summaries(deployment):
    async with reasoning_model() as model:
        assert model.thinking == {"type": "adaptive", "display": "summarized"}


@pytest.mark.asyncio
async def test_foundry_requires_configured_deployment(monkeypatch):
    monkeypatch.delenv("FOUNDRY_MODEL", raising=False)

    with pytest.raises(ValueError, match="Set FOUNDRY_MODEL"):
        async with reasoning_model():
            pass
