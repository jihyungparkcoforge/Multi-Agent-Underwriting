"""Standalone intake contract tests, independent of orchestration and live services."""

import json
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass, field

import pytest

from underwriting.intake import IntakeValidationError, intake_agent


@dataclass
class ScriptedIntakeModel:
    # Replace only the external LLM call; intake parsing and validation stay real.
    # Scripted replies test application behavior, not live model reasoning quality.
    response: str
    calls: list[dict[str, object]] = field(default_factory=list)

    async def complete(self, application: Mapping[str, object]) -> str:
        self.calls.append(dict(application))
        return self.response


@pytest.fixture
def application() -> dict[str, object]:
    return {
        "company_id": "C001",
        "company_name": "Example Office Supplies",
        "company_description": "We sell office supplies to local businesses.",
        "annual_revenue": 750000,
        "number_of_employees": 6,
        "total_payroll": 300000,
        "number_of_vehicles": 0,
        "building_construction": "Non-combustible",
        "state": "New York",
        "lob": "general liability",
        "task": "appetite_check",
    }


@pytest.fixture
def valid_response() -> dict[str, object]:
    return {
        "business_summary": "The company sells office supplies to local businesses.",
        "issues": [],
        "reason": "The application describes its operations and requested coverage.",
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "summary",
    [
        pytest.param("The company sells office supplies.", id="business-description"),
        pytest.param("x" * 500, id="maximum-length-summary"),
    ],
)
async def test_intake_returns_the_business_summary(
    application: dict[str, object], valid_response: dict[str, object], summary: str
) -> None:
    valid_response["business_summary"] = summary
    model = ScriptedIntakeModel(json.dumps(valid_response))

    result = await intake_agent(application, model=model)

    assert result.business_summary == summary


@pytest.mark.asyncio
async def test_intake_passes_the_original_application_to_the_model(
    application: dict[str, object], valid_response: dict[str, object]
) -> None:
    model = ScriptedIntakeModel(json.dumps(valid_response))

    await intake_agent(application, model=model)

    assert model.calls == [application]


@pytest.mark.asyncio
async def test_intake_preserves_the_original_application(
    application: dict[str, object], valid_response: dict[str, object]
) -> None:
    original = deepcopy(application)
    model = ScriptedIntakeModel(json.dumps(valid_response))

    await intake_agent(application, model=model)

    assert application == original


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "issues",
    [
        pytest.param([], id="no-issues"),
        pytest.param(["missing_business_description"], id="missing-description"),
        pytest.param(["ambiguous_business_activity"], id="ambiguous-activity"),
        pytest.param(["conflicting_application_details"], id="conflicting-details"),
        pytest.param(["missing_line_of_business"], id="missing-coverage"),
        pytest.param(
            [
                "missing_business_description",
                "ambiguous_business_activity",
                "conflicting_application_details",
                "missing_line_of_business",
            ],
            id="four-distinct-codes",
        ),
    ],
)
async def test_intake_preserves_allowed_issue_codes(
    application: dict[str, object], valid_response: dict[str, object], issues: list[str]
) -> None:
    valid_response["issues"] = issues
    model = ScriptedIntakeModel(json.dumps(valid_response))

    result = await intake_agent(application, model=model)

    assert result.issues == tuple(issues)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "reason",
    [
        pytest.param("Business operations are stated.", id="short-explanation"),
        pytest.param("x" * 300, id="maximum-length-explanation"),
    ],
)
async def test_intake_preserves_the_model_explanation(
    application: dict[str, object], valid_response: dict[str, object], reason: str
) -> None:
    valid_response["reason"] = reason
    model = ScriptedIntakeModel(json.dumps(valid_response))

    result = await intake_agent(application, model=model)

    assert result.reason == reason


@pytest.mark.asyncio
@pytest.mark.parametrize("missing_field", ["business_summary", "issues", "reason"])
async def test_intake_rejects_missing_response_fields(
    application: dict[str, object], valid_response: dict[str, object], missing_field: str
) -> None:
    del valid_response[missing_field]
    model = ScriptedIntakeModel(json.dumps(valid_response))

    with pytest.raises(IntakeValidationError, match=missing_field):
        await intake_agent(application, model=model)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("field_name", "invalid_value"),
    [
        pytest.param("business_summary", "", id="empty-summary"),
        pytest.param("business_summary", "   ", id="blank-summary"),
        pytest.param("business_summary", None, id="null-summary"),
        pytest.param("business_summary", ["Retail business"], id="non-string-summary"),
        pytest.param("business_summary", "x" * 501, id="summary-exceeds-limit"),
        pytest.param("issues", "missing_business_description", id="issues-must-be-a-list"),
        pytest.param("issues", None, id="null-issues"),
        pytest.param("issues", [123], id="non-string-issue"),
        pytest.param("issues", ["invented_issue"], id="unsupported-issue"),
        pytest.param(
            "issues",
            ["missing_business_description", "missing_business_description"],
            id="duplicate-issue",
        ),
        pytest.param("reason", None, id="null-explanation"),
        pytest.param("reason", 123, id="non-string-explanation"),
        pytest.param("reason", "x" * 301, id="explanation-exceeds-limit"),
    ],
)
async def test_intake_rejects_invalid_response_fields(
    application: dict[str, object],
    valid_response: dict[str, object],
    field_name: str,
    invalid_value: object,
) -> None:
    valid_response[field_name] = invalid_value
    model = ScriptedIntakeModel(json.dumps(valid_response))

    with pytest.raises(IntakeValidationError, match=field_name):
        await intake_agent(application, model=model)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "response",
    [
        pytest.param("not json", id="malformed-json"),
        pytest.param("[]", id="array-response"),
        pytest.param("null", id="null-response"),
        pytest.param('"Retail business"', id="string-response"),
    ],
)
async def test_intake_rejects_responses_that_are_not_json_objects(
    application: dict[str, object], response: str
) -> None:
    model = ScriptedIntakeModel(response)

    with pytest.raises(IntakeValidationError, match="JSON object"):
        await intake_agent(application, model=model)


@pytest.mark.asyncio
async def test_intake_rejects_model_generated_state_fields(
    application: dict[str, object], valid_response: dict[str, object]
) -> None:
    valid_response["case_id"] = "model-controlled-id"
    model = ScriptedIntakeModel(json.dumps(valid_response))

    with pytest.raises(IntakeValidationError, match="case_id"):
        await intake_agent(application, model=model)
