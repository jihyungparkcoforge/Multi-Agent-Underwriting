import pytest
from langchain_core.tools import ToolException

from underwriting.risk_scoring.rules import get_scoring_rules


def test_scoring_lookup_without_metric_ids_returns_all_active_clauses():
    result = get_scoring_rules.invoke({})

    assert len(result["rules"]) == 5


def test_scoring_lookup_rejects_unrecognized_metric_id():
    with pytest.raises(ToolException, match="unknown_metric"):
        get_scoring_rules.invoke({"metric_ids": ["unknown_metric"]})
