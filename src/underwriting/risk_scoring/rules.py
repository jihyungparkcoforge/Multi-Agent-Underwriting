"""Versioned policy shared by the lookup tool and the deterministic scorer."""

import json
from bisect import bisect_left
from decimal import Decimal
from functools import cache
from pathlib import Path
from typing import Literal

from langchain_core.tools import tool

POLICY_VERSION = "commercial-gl-v1"
POLICY_FILE = Path(__file__).resolve().parents[3] / "data/policy" / f"{POLICY_VERSION}-scoring.json"
MetricId = Literal[
    "operating_experience", "claim_count", "largest_loss", "revenue", "safety_controls"
]


@cache
def scoring_policy() -> dict:
    policy = json.loads(POLICY_FILE.read_text())
    if policy["version"] != POLICY_VERSION:
        raise ValueError("Scoring policy version mismatch")
    return policy


def band_points(metric: MetricId, value: int | Decimal) -> int:
    rule = scoring_policy()["metrics"][metric]
    return rule["points_by_band"][bisect_left(rule["upper_bounds_inclusive"], value)]


def clause_id(metric: str) -> str:
    return f"{POLICY_VERSION}#{metric}"


@tool(response_format="content_and_artifact")
def get_scoring_rules(metric_ids: list[MetricId]) -> tuple[dict, list[str]]:
    """Read one or more commercial risk scoring clauses. Request all five in one call."""
    policy = scoring_policy()
    rules = {clause_id(metric): policy["metrics"][metric] for metric in metric_ids}
    return {
        "version": policy["version"],
        "claim_window_years": policy["claim_window_years"],
        "bands": "Read points in threshold order. The final entry applies above the last bound.",
        "rules": rules,
    }, list(rules)
