"""Gemini PDF provider boundary; implementation follows adapter contract tests."""

from collections.abc import Sequence
from dataclasses import dataclass

from google import genai

from underwriting.pdf_intake import PdfDocument


@dataclass(frozen=True)
class ModelCall:
    model: str
    duration_seconds: float
    usage: dict[str, object] | None
    status: str


class GeminiPdfModel:
    def __init__(self, client: genai.Client, model: str = "gemini-4-neon") -> None:
        self.client = client
        self.model = model
        self.calls: list[ModelCall] = []

    async def complete(self, documents: Sequence[PdfDocument]) -> str:
        raise NotImplementedError("Gemini adapter is not implemented")
