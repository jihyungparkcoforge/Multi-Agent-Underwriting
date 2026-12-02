"""Search contract for the synthetic public portal and company websites."""

from underwriting import enrichment

COMPANY_QUERY = "Example Office Services New York"


def test_search_finds_company_registry_entry():
    results = enrichment.search_company_sources(COMPANY_QUERY)

    assert "registry-ny-example-office-services" in {result.source_id for result in results}


def test_search_finds_company_services_page():
    results = enrichment.search_company_sources(COMPANY_QUERY)

    assert "example-office-services-website" in {result.source_id for result in results}


def test_search_by_region_and_industry_finds_public_statistics():
    query = "New York office services industry statistics"

    results = enrichment.search_company_sources(query)

    assert "industry-statistics-ny-office-services" in {result.source_id for result in results}


def test_search_with_no_matching_terms_returns_no_sources():
    results = enrichment.search_company_sources("zzznomatchingtermzzz")

    assert list(results) == []
