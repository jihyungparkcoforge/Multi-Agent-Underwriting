"""Load a dated, private underwriting record for a verified registry identity."""

import json
import logging
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

from underwriting.enrichment.agent import BusinessIdentity, EnrichmentResult, InspectionFinding
from underwriting.risk_scoring.policy import RiskEvidence


@dataclass(frozen=True)
class VerifiedEnrichment(EnrichmentResult):
    risk_evidence: RiskEvidence = field()
    inspection_review: InspectionFinding | None = None


def attach_scoring_evidence(
    applicant: BusinessIdentity, research: EnrichmentResult, records_path: Path, as_of: date
) -> VerifiedEnrichment:
    registry_ids = {r.source_id for r in research.registry_records if r.identity == applicant}
    if len(registry_ids) != 1:
        raise ValueError("Scoring requires one verified registry identity")

    try:
        records = json.loads(records_path.read_text())
    except OSError as error:
        raise ValueError("Private evidence file could not be read") from error
    if not isinstance(records, list):
        raise ValueError("Expected a list of private evidence records")

    matches = []
    latest = None
    for index, record in enumerate(records):
        if not isinstance(record, dict) or not isinstance(record.get("registry_source_id"), str):
            logging.getLogger(__name__).warning(
                "Missing registry identity in evidence row %d", index
            )
            continue
        if record["registry_source_id"] not in registry_ids:
            continue
        try:
            observed_on = date.fromisoformat(record["observed_on"])
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"Invalid observation date in matched evidence row {index}") from error
        if observed_on > as_of:
            continue
        if latest is None or observed_on > latest:
            latest = observed_on
            matches = [record]
        elif observed_on == latest:
            matches.append(record)
    if len(matches) != 1:
        raise ValueError("Expected one current record for the verified registry identity")

    evidence = RiskEvidence.model_validate(matches[0])
    return VerifiedEnrichment(
        research.registry_records, evidence, research.discrepancies, agreement=research.agreement
    )
