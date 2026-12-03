"""Run a stage with a second provider only after a transient model-service failure."""

import os
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from typing import ParamSpec, TypeVar

from anthropic import APIConnectionError, APIError, APIStatusError, AsyncAnthropic
from langchain_anthropic import ChatAnthropic
from langchain_google_genai.chat_models import GoogleAPIError, GoogleRateLimitError

P = ParamSpec("P")
T = TypeVar("T")


def with_provider_fallback(
    primary: Callable[P, Awaitable[T]],
    backup: Callable[P, Awaitable[T]],
    on_switch: Callable[[], None],
) -> Callable[P, Awaitable[T]]:
    async def invoke(*args: P.args, **kwargs: P.kwargs) -> T:
        try:
            return await primary(*args, **kwargs)
        except APIStatusError as error:
            if error.status_code not in {408, 429} and error.status_code < 500:
                raise
        except (APIConnectionError, GoogleAPIError, GoogleRateLimitError):
            pass

        on_switch()
        try:
            return await backup(*args, **kwargs)
        except APIError as error:
            # The normal graph referral produces the ticket; do not restart a failed backup.
            raise ValueError(f"OpenRouter request failed ({type(error).__name__})") from error

    return invoke


def fallback_model_name() -> str:
    return os.environ.get("OPENROUTER_MODEL") or "anthropic/claude-sonnet-4.6"


@asynccontextmanager
async def openrouter_model() -> AsyncIterator[ChatAnthropic]:
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        raise SystemExit("Automatic fallback requires OPENROUTER_API_KEY")

    async with AsyncAnthropic(
        base_url="https://openrouter.ai/api", auth_token=key, timeout=30, max_retries=0
    ) as client:
        yield ChatAnthropic.model_validate(
            {
                "model": fallback_model_name(),
                "async_client": client,
                "max_tokens": 2048,
                "max_retries": 0,
            }
        )
