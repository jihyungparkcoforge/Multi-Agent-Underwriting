"""Run a stage with a second provider only after a transient model-service failure."""

import logging
import os
from collections.abc import AsyncGenerator, Awaitable, Callable
from contextlib import asynccontextmanager
from typing import ParamSpec, TypeVar

from anthropic import APIConnectionError, APIError, APIStatusError, AsyncAnthropic
from langchain_anthropic import ChatAnthropic
from langchain_google_genai.chat_models import GoogleAPIError, GoogleRateLimitError

from underwriting.providers.settings import model_name, timeout_seconds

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
        except (APIStatusError, APIConnectionError, GoogleAPIError, GoogleRateLimitError) as error:
            if (
                isinstance(error, APIStatusError)
                and error.status_code not in {408, 429}
                and error.status_code < 500
            ):
                raise
            primary_failure = type(error).__name__
            status = getattr(error, "status_code", None) or getattr(error, "code", None)
            if isinstance(status, int):
                primary_failure += f", HTTP {status}"

        logging.getLogger(__name__).warning(
            "Primary failed (%s). Switching to OpenRouter.", primary_failure
        )
        on_switch()
        try:
            return await backup(*args, **kwargs)
        except APIError as error:
            # The normal graph referral produces the ticket; do not restart a failed backup.
            raise ValueError(
                f"Primary failed ({primary_failure}). "
                f"OpenRouter request failed ({type(error).__name__})"
            ) from error

    return invoke


def fallback_model_name() -> str:
    return model_name("OPENROUTER_MODEL")


@asynccontextmanager
async def openrouter_model() -> AsyncGenerator[ChatAnthropic, None]:
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        raise SystemExit("Automatic fallback requires OPENROUTER_API_KEY")

    async with AsyncAnthropic(
        base_url="https://openrouter.ai/api",
        auth_token=key,
        timeout=timeout_seconds("openrouter"),
        max_retries=0,
    ) as client:
        yield ChatAnthropic.model_validate(
            {
                "model": fallback_model_name(),
                "async_client": client,
                "max_tokens": 2048,
                "max_retries": 0,
            }
        )
