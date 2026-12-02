"""Standalone enrichment evidence selection before connecting intake."""

from underwriting.enrichment import BusinessIdentity, SourceRecord, matching_sources


def test_matching_sources_excludes_same_name_registry_record_from_another_state():
    applicant = BusinessIdentity("Example Office Services", "New York")
    other = SourceRecord("registry-nj", BusinessIdentity("Example Office Services", "New Jersey"))
    local = SourceRecord("registry-ny", BusinessIdentity("Example Office Services", "New York"))

    accepted = matching_sources(applicant, [other, local])

    assert [source.source_id for source in accepted] == ["registry-ny"]
