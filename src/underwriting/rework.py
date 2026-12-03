"""A scoring request to recheck one part of a verified business record."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class EvidenceRecheck(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    field: Literal["activity_codes", "established_date", "history", "financials", "safety_controls"]
    source_id: str = Field(min_length=1)
    reason: str = Field(min_length=1)


class RecheckRequested(ValueError):
    def __init__(self, request: EvidenceRecheck):
        self.request = request
        super().__init__(f"Recheck {request.field} from {request.source_id}: {request.reason}")
