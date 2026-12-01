"""Intake contracts; behavior will be implemented after the red test commit."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal, Protocol

VehicleUse = Literal["personal", "commute", "commercial", "unknown"]
IntakeIssue = Literal[
    "missing_vehicle_use",
    "conflicting_vehicle_use",
    "accident_history_mismatch",
    "violation_history_mismatch",
]


@dataclass(frozen=True)
class IntakeResult:
    vehicle_use: VehicleUse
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
