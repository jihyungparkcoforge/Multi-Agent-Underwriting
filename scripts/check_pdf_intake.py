"""Run one synthetic PDF through Gemini; save local evidence, never credentials.

Run with: PYTHONPATH=src uv run --env-file .env python scripts/check_pdf_intake.py
"""

import asyncio
import hashlib
import json
import os
from dataclasses import asdict
from pathlib import Path

from google import genai
from google.genai import types

from underwriting.gemini import GeminiPdfModel
from underwriting.pdf_intake import PdfDocument, pdf_intake_agent

ROOT = Path(__file__).resolve().parents[1]


async def main() -> None:
    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        raise SystemExit("GEMINI_API_KEY is required")
    path = ROOT / "data/mock/pdf/office-services.pdf"
    document = PdfDocument("application", path.read_bytes())
    output = ROOT / "artifacts/intake"
    output.mkdir(parents=True, exist_ok=True)
    client = genai.Client(
        api_key=key,
        http_options=types.HttpOptions(
            timeout=30_000, retry_options=types.HttpRetryOptions(attempts=1)
        ),
    )
    model = GeminiPdfModel(client, os.environ.get("GEMINI_MODEL", "gemini-4-neon"))
    report: dict[str, object] = {
        "model": model.model,
        "pdf_sha256": hashlib.sha256(document.content).hexdigest(),
    }
    try:
        result = await pdf_intake_agent([document], model=model)
        report["result"] = {
            "fields": dict(result.fields),
            "evidence": [asdict(item) for item in result.evidence],
            "issues": [asdict(item) for item in result.issues],
            "business_summary": result.business_summary,
            "reason": result.reason,
        }
        # Evaluate only after inference; expected values never enter the request.
        expected = json.loads((ROOT / "evaluation/mock/intake/office-services.json").read_text())[
            "fields"
        ]
        report["field_matches"] = {
            name: result.fields[name] == value for name, value in expected.items()
        }
        report["status"] = "success"
    except Exception as error:
        # Do not serialize arbitrary provider error text, URLs, or request headers.
        report["status"] = "error"
        report["error_type"] = type(error).__name__
        if isinstance(error, genai.errors.APIError):
            report["http_status"] = error.code
    finally:
        report["calls"] = [asdict(call) for call in model.calls]
        await client.aio.aclose()
        client.close()
        (output / "gemini-check.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: report[k] for k in ("model", "status")}, indent=2))
    if report["status"] != "success":
        print("See artifacts/intake/gemini-check.json for sanitized failure details.")
        raise SystemExit(1)
    print("Field matches:", report["field_matches"])


if __name__ == "__main__":
    asyncio.run(main())
