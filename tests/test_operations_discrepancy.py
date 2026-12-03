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


@pytest.mark.parametrize(
    "change",
    [
        pytest.param({"application_affirms": False}, id="reversed-claims"),
        pytest.param({"website_quote": "pack frames"}, id="no-opposing-claim"),
        pytest.param({"website_id": "other-company"}, id="unrelated-website"),
    ],
)
def test_j_finding_with_incorrect_evidence_fails(change):
    finding = {
        **EXPECTED,
        "application_quote": "manufactures custom aluminum pack frames",
        "website_quote": "all pack frames are bought finished from suppliers",
        **change,
    }

    assert not matches_discrepancy([finding], EXPECTED)
