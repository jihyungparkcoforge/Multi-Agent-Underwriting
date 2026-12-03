"""Check a workflow report against one company's expected operations conflict."""

import argparse
import json
from pathlib import Path


def matches_discrepancy(findings, expected):
    def matches(finding):
        return (
            expected["activity"] in finding["activity"].casefold().split()
            and finding["application_affirms"] == expected["application_affirms"]
            and finding["document_id"] == expected["document_id"]
            and finding["page"] == expected["page"]
            and finding["website_id"] == expected["website_id"]
            and any(
                term in finding["application_quote"].casefold()
                for term in expected["application_terms"]
            )
            and any(
                term in finding["website_quote"].casefold() for term in expected["website_terms"]
            )
            and all(
                expected["subject"] in finding[key].casefold()
                for key in ("application_quote", "website_quote")
            )
        )

    return any(matches(finding) for finding in findings)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("company_id")
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    cases = json.loads(Path(__file__).with_name("policy-cases.json").read_text())["cases"]
    case = next(c for c in cases if c["company_id"] == args.company_id)
    report = json.loads(args.report.read_text())
    if not matches_discrepancy(report["discrepancies"], case["expected_discrepancy"]):
        raise SystemExit("Expected source disagreement missing or incorrectly attributed")
    print("Expected source disagreement found.")
