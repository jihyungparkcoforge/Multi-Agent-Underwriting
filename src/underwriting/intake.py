"""Standalone intake with a provider boundary and validated model output."""

import json
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass
from typing import Literal, Protocol

IntakeIssue = Literal[
    "missing_business_description",
    "ambiguous_business_activity",
    "conflicting_application_details",
    "missing_line_of_business",
]

_ISSUE_CODES: dict[str, IntakeIssue] = {
    "missing_business_description": "missing_business_description",
    "ambiguous_business_activity": "ambiguous_business_activity",
    "conflicting_application_details": "conflicting_application_details",
    "missing_line_of_business": "missing_line_of_business",
}
_RESPONSE_FIELDS = {"business_summary", "issues", "reason"}


@dataclass(frozen=True)
class IntakeResult:
    business_summary: str
    issues: tuple[IntakeIssue, ...]
    reason: str


class IntakeModel(Protocol):
    """Provider boundary returning the model's JSON text for an application."""

    async def complete(self, application: Mapping[str, object]) -> str: ...


class IntakeValidationError(ValueError):
    """The model response does not satisfy the intake output contract."""


def _parse_response(response: str) -> dict[str, object]:
    try:
        payload = json.loads(response)
    except json.JSONDecodeError as error:
        raise IntakeValidationError("Intake response must be a JSON object") from error
    if not isinstance(payload, dict):
        raise IntakeValidationError("Intake response must be a JSON object")

    missing = _RESPONSE_FIELDS - payload.keys()
    unexpected = payload.keys() - _RESPONSE_FIELDS
    if missing:
        raise IntakeValidationError(f"Missing response fields: {', '.join(sorted(missing))}")
    if unexpected:
        raise IntakeValidationError(f"Unexpected response fields: {', '.join(sorted(unexpected))}")
    return payload


def _validate_text(value: object, field_name: str, *, limit: int, required: bool) -> str:
    if not isinstance(value, str):
        raise IntakeValidationError(f"{field_name} must be a string")
    if required and not value.strip():
        raise IntakeValidationError(f"{field_name} must not be blank")
    if len(value) > limit:
        raise IntakeValidationError(f"{field_name} must not exceed {limit} characters")
    return value


def _validate_issues(value: object) -> tuple[IntakeIssue, ...]:
    if not isinstance(value, list):
        raise IntakeValidationError("issues must be a list")
    issues: list[IntakeIssue] = []
    for code in value:
        if not isinstance(code, str) or code not in _ISSUE_CODES:
            raise IntakeValidationError(f"issues contains an unsupported code: {code!r}")
        issue = _ISSUE_CODES[code]
        if issue in issues:
            raise IntakeValidationError(f"issues contains a duplicate code: {issue}")
        issues.append(issue)
    return tuple(issues)


async def intake_agent(
    raw_application: Mapping[str, object], *, model: IntakeModel
) -> IntakeResult:
    """Interpret an application and validate the small intake response."""
    response = await model.complete(deepcopy(dict(raw_application)))
    payload = _parse_response(response)
    return IntakeResult(
        business_summary=_validate_text(
            payload["business_summary"], "business_summary", limit=500, required=True
        ),
        issues=_validate_issues(payload["issues"]),
        reason=_validate_text(payload["reason"], "reason", limit=300, required=False),
    )
