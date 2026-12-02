"""Run one synthetic PDF through Gemini; save local evidence, never credentials.

Run with: PYTHONPATH=src uv run --env-file .env python scripts/check_pdf_intake.py
"""

import asyncio
import hashlib
import json
from pathlib import Path

from langsmith import trace

from underwriting.intake import IntakeValidationError, pdf_intake_agent
from underwriting.intake.pdf import PdfDocument
from underwriting.providers.gemini import create_chat_model

ROOT = Path(__file__).resolve().parents[1]


async def main() -> None:
    path = ROOT / "data/pdf/office-services.pdf"
    document = PdfDocument("application", path.read_bytes())
    output = ROOT / "artifacts/intake"
    output.mkdir(parents=True, exist_ok=True)
    chat_model = create_chat_model()
    report: dict[str, object] = {
        "model": chat_model.model,
        "pdf_sha256": hashlib.sha256(document.content).hexdigest(),
    }
    try:
        with trace(
            "underwriting_case", inputs={"application": path.name, "sha256": report["pdf_sha256"]}
        ) as case:
            result = await pdf_intake_agent([document], model=chat_model)
            report["result"] = result.as_report()
            case.end(outputs={"intake": report["result"]})
        # Evaluate only after inference; expected values never enter the request.
        expected = json.loads((ROOT / "evaluation/office-services-intake.json").read_text())[
            "fields"
        ]
        report["field_matches"] = {
            name: result.fields[name] == value for name, value in expected.items()
        }
        report["status"] = "success"
    except IntakeValidationError as error:
        report["status"] = "extraction_rejected"
        report["error_type"] = "IntakeValidationError"
        report["reason"] = str(error)
    except Exception as error:
        # Do not serialize arbitrary provider error text, URLs, or request headers.
        report["status"] = "error"
        report["error_type"] = type(error).__name__
        status_code = getattr(error, "code", None)
        if isinstance(status_code, int):
            report["http_status"] = status_code
    finally:
        await chat_model.aclose()
        (output / "gemini-check.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: report[k] for k in ("model", "status")}, indent=2))
    if report["status"] != "success":
        print("See artifacts/intake/gemini-check.json for sanitized failure details.")
        raise SystemExit(1)
    print("Field matches:", report["field_matches"])


if __name__ == "__main__":
    asyncio.run(main())
