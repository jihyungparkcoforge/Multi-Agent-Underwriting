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
    raise NotImplementedError("Enrichment source matching is not implemented")
