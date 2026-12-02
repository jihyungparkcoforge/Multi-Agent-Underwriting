"""Versioned policy shared by the lookup tool and the deterministic scorer."""

from bisect import bisect_left
from decimal import Decimal

from langchain_core.tools import ToolException, tool

from underwriting.policies import active_policy, clause_id


def band_points(metric: str, value: int | Decimal) -> int:
    rule = active_policy()["metrics"][metric]
    return rule["points_by_band"][bisect_left(rule["upper_bounds_inclusive"], value)]


@tool(response_format="content_and_artifact")
def get_scoring_rules(metric_ids: list[str] | None = None) -> tuple[dict, list[str]]:
    """Read named scoring clauses. Omit metric_ids to retrieve all active clauses."""
    policy = active_policy()
    metrics = policy["metrics"]
    requested = metrics.keys() if metric_ids is None else metric_ids
    unknown = set(requested).difference(metrics)
    if unknown:
        raise ToolException(f"Unknown scoring metrics: {', '.join(sorted(unknown))}")
    rules = {clause_id(metric): metrics[metric] for metric in requested}
    return {
        "version": policy["version"],
        "claim_window_years": policy["claim_window_years"],
        "bands": "Read points in threshold order. The final entry applies above the last bound.",
        "rules": rules,
    }, list(rules)
