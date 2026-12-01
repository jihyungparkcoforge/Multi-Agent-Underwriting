"""Intake contracts; behavior will be implemented after the red test commit."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal, Protocol

IntakeIssue = Literal[
    "missing_business_description",
    "ambiguous_business_activity",
    "conflicting_application_details",
    "missing_line_of_business",
]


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


async def intake_agent(
    raw_application: Mapping[str, object], *, model: IntakeModel
) -> IntakeResult:
    """Interpret an application and validate the small intake response."""
    raise NotImplementedError("Intake agent is not implemented")
