"""Search behavior against the synthetic search provider over HTTP."""

from urllib.parse import urlsplit

import pytest
from httpx import AsyncClient

from underwriting.enrichment.web_research import build_research_tools

pytestmark = pytest.mark.slow


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("query", "expected_source"),
    [
        pytest.param(
            "Example Office Services New York", "registry-ny-example-office-services", id="registry"
        ),
        pytest.param(
            "Example Office Services New York", "example-office-services-website", id="company"
        ),
        pytest.param(
            "New York office services industry statistics",
            "industry-statistics-ny-office-services",
            id="industry",
        ),
    ],
)
async def test_search_discovers_relevant_publication(mock_web_url, query, expected_source):
    async with AsyncClient(base_url=mock_web_url) as client:
        search, _ = build_research_tools(client)

        results = await search.ainvoke({"query": query})

    assert expected_source in {result["source_id"] for result in results}


@pytest.mark.asyncio
async def test_search_without_matching_terms_returns_no_sources(mock_web_url):
    async with AsyncClient(base_url=mock_web_url) as client:
        search, _ = build_research_tools(client)

        results = await search.ainvoke({"query": "zzznomatchingtermzzz"})

    assert results == []


@pytest.mark.asyncio
async def test_search_discovers_company_page_by_body_text(mock_web_url):
    async with AsyncClient(base_url=mock_web_url) as client:
        search, _ = build_research_tools(client)

        results = await search.ainvoke({"query": "cancellations"})

    assert [result["source_id"] for result in results] == ["example-office-services-website"]


@pytest.mark.asyncio
async def test_search_returns_publications_from_two_independent_sites(mock_web_url):
    async with AsyncClient(base_url=mock_web_url) as client:
        search, _ = build_research_tools(client)

        results = await search.ainvoke({"query": "Example Office Services"})

    assert len({urlsplit(result["url"]).netloc for result in results}) == 2
