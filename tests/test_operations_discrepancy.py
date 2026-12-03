import json
from pathlib import Path

import pytest

from evaluation.check_discrepancy import matches_discrepancy

ROOT = Path(__file__).resolve().parents[1]
CASES = json.loads((ROOT / "evaluation/policy-cases.json").read_text())["cases"]
EXPECTED = next(case for case in CASES if case["company_id"] == "J")["expected_discrepancy"]


def test_j_missing_enrichment_finding_fails_even_when_recommendation_denies():
    report = {"recommendation": {"decision": "deny"}, "discrepancies": []}

    assert not matches_discrepancy(report["discrepancies"], EXPECTED)


@pytest.mark.parametrize("application_affirms", [False], ids=["website-affirms-manufacturing"])
def test_j_reversed_source_claims_fail(application_affirms):
    finding = {**EXPECTED, "application_affirms": application_affirms}

    assert not matches_discrepancy([finding], EXPECTED)
