"""Standalone enrichment evidence selection before connecting intake."""

from underwriting.enrichment import BusinessIdentity, SourceRecord, matching_sources

APPLICANT = BusinessIdentity("Example Office Services", "New York")


def test_matching_sources_accepts_registry_record_for_applicant():
    record = SourceRecord("registry-ny", APPLICANT)

    accepted = matching_sources(APPLICANT, [record])

    assert accepted == (record,)


def test_matching_sources_excludes_same_name_registry_record_from_another_state():
    other = SourceRecord("registry-nj", BusinessIdentity("Example Office Services", "New Jersey"))

    accepted = matching_sources(APPLICANT, [other])

    assert accepted == ()


def test_matching_sources_excludes_another_company_registered_in_same_state():
    other = SourceRecord("registry-repair", BusinessIdentity("Example Repair Shop", "New York"))

    accepted = matching_sources(APPLICANT, [other])

    assert accepted == ()


def test_matching_sources_keeps_only_applicant_record_among_similar_candidates():
    local = SourceRecord("registry-ny", APPLICANT)
    other = SourceRecord("registry-nj", BusinessIdentity("Example Office Services", "New Jersey"))

    accepted = matching_sources(APPLICANT, [other, local])

    assert accepted == (local,)


def test_matching_sources_returns_no_evidence_when_search_has_no_candidates():
    assert matching_sources(APPLICANT, []) == ()
