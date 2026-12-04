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


@pytest.fixture
def record_disagreement():
    from underwriting.enrichment.discrepancy import discrepancy_tool
    from underwriting.intake.validation import FieldEvidence

    declaration = FieldEvidence("company_description", "application", 1, "We manufacture packs.")
    pages = {"company-site": "Alpine Packs, Vermont. We buy finished packs."}
    tool = discrepancy_tool([declaration], pages, "Alpine Packs", "Vermont")
    args = dict(
        activity="manufacturing",
        affirmed_by="application",
        document_id="application",
        page=1,
        application_quote=declaration.quote,
        website_id="company-site",
        website_quote="We buy finished packs.",
    )

    def record(**changes):
        return tool.invoke(
            {"name": tool.name, "type": "tool_call", "id": "check", "args": {**args, **changes}}
        )

    return record


def test_discrepancy_preserves_verified_website_quote(record_disagreement):
    result = record_disagreement()

    assert result.artifact.website_quote == "We buy finished packs."


@pytest.mark.parametrize(
    "change",
    [
        pytest.param({"page": 2}, id="wrong-application-page"),
        pytest.param({"application_quote": "   "}, id="empty-application-quote"),
        pytest.param({"website_id": "unread-site"}, id="unread-website"),
        pytest.param({"website_quote": "We manufacture packs."}, id="wrong-website-quote"),
    ],
)
def test_discrepancy_with_unsupported_citation_creates_no_finding(record_disagreement, change):
    result = record_disagreement(**change)

    assert result.artifact is None


@pytest.mark.parametrize(
    ("website_id", "expected"),
    [
        pytest.param("company-site", True, id="retrieved-company-website"),
        pytest.param("unread", False, id="unread-website"),
    ],
)
def test_agreement_requires_both_citations(website_id, expected):
    from underwriting.enrichment.discrepancy import agreement_tool
    from underwriting.intake.validation import FieldEvidence

    quote = "We repair appliances."
    declaration = FieldEvidence("company_description", "application", 1, quote)
    tool = agreement_tool(
        [declaration], {"company-site": f"Alpine, Vermont. {quote}"}, "Alpine", "Vermont"
    )
    args = dict(
        document_id="application",
        page=1,
        application_quote=quote,
        website_id=website_id,
        website_quote=quote,
    )

    result = tool.invoke({"name": tool.name, "type": "tool_call", "id": "review", "args": args})

    assert (result.artifact is not None) is expected
