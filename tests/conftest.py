"""HTTP endpoint for the Docker integration tests."""

import os

import pytest


@pytest.fixture(scope="session")
def mock_web_url() -> str:
    url = os.environ.get("MOCK_WEB_URL")
    if not url:
        pytest.skip("Run ./scripts/test-docker to start the search service")
    return url
