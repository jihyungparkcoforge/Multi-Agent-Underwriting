"""Identity checks on enrichment sources before accepting their evidence."""

from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class BusinessIdentity:
    company_name: str
    state: str


@dataclass(frozen=True)
class SourceRecord:
    source_id: str
    identity: BusinessIdentity


def matching_sources(
    applicant: BusinessIdentity, candidates: Sequence[SourceRecord]
) -> tuple[SourceRecord, ...]:
    """Select registry records matching both declared name and jurisdiction."""
    return tuple(record for record in candidates if record.identity == applicant)
