"""Load a dated, private underwriting record for a verified registry identity."""

import json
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

    records = json.loads(records_path.read_text())
    matches = [
        record
        for record in records
        if record["registry_source_id"] in registry_ids
        and record["observed_on"] == as_of.isoformat()
    ]
    if len(matches) != 1:
        raise ValueError("Expected one current record for the verified registry identity")

    evidence = RiskEvidence.model_validate(matches[0])
    return VerifiedEnrichment(research.registry_records, evidence, research.discrepancies)
