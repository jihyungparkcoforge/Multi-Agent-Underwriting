"""LangChain reasoning model backed by the configured Claude deployment on Foundry."""

import os
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

from anthropic import AnthropicFoundry, AsyncAnthropicFoundry
from langchain_anthropic import ChatAnthropic

from underwriting.providers.settings import timeout_seconds


@asynccontextmanager
async def reasoning_model() -> AsyncGenerator[ChatAnthropic, None]:
    deployment = os.environ.get("FOUNDRY_MODEL")
    if not deployment:
        raise ValueError("Set FOUNDRY_MODEL to the Foundry deployment name")
    # Both SDK transports use the same Foundry deployment and its native authentication.
    timeout = timeout_seconds("foundry")
    with AnthropicFoundry(timeout=timeout, max_retries=0) as sync_client:
        async with AsyncAnthropicFoundry(timeout=timeout, max_retries=0) as async_client:
            yield ChatAnthropic.model_validate(
                {
                    "model": deployment,
                    "client": sync_client,
                    "async_client": async_client,
                    "max_tokens": 2048,
                    "thinking": {"type": "adaptive", "display": "summarized"},
                }
            )
