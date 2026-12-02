"""Run the synthetic office application through scoring or the full workflow."""

import argparse
import asyncio
import json
import os
from dataclasses import asdict
from datetime import date
from functools import partial
from pathlib import Path
from uuid import UUID

from langchain_core.tracers.langchain import wait_for_all_tracers

from underwriting.case_memory import CaseRun
from underwriting.enrichment import enrichment_agent
from underwriting.intake import pdf_intake_agent
from underwriting.intake.pdf import PdfDocument
from underwriting.providers.foundry import reasoning_model
from underwriting.providers.gemini import create_chat_model
from underwriting.recommendation import recommendation_agent
from underwriting.risk_scoring import risk_scoring_agent
from underwriting.workflow import run_recommendation_workflow, run_scoring_workflow


async def main(include_recommendation: bool) -> None:
    root = Path(__file__).resolve().parents[1]
    filename = os.environ.get("APPLICATION_PDF", "office-services.pdf")
    if Path(filename).name != filename or not filename.endswith(".pdf"):
        raise ValueError("APPLICATION_PDF must name a PDF in data/pdf")
    document = PdfDocument("application", (root / "data/pdf" / filename).read_bytes())
    run = CaseRun()
    gemini = create_chat_model()
    try:
        async with reasoning_model() as foundry:
            workflow = (
                partial(
                    run_recommendation_workflow,
                    recommendation=partial(recommendation_agent, model=foundry, case_run=run),
                )
                if include_recommendation
                else run_scoring_workflow
            )
            result = await workflow(
                [document],
                intake=partial(pdf_intake_agent, model=gemini),
                enrichment=partial(
                    enrichment_agent,
                    model=foundry,
                    case_run=run,
                    web_base_url=os.environ["MOCK_WEB_URL"],
                ),
                scoring=partial(risk_scoring_agent, model=foundry, case_run=run),
                records_path=root / "data/enrichment.json",
                as_of=date(2026, 12, 1),
                config={"run_id": UUID(run.run_id), "metadata": {"case_id": run.case_id}},
            )
    finally:
        await gemini.aclose()
        wait_for_all_tracers()
    fields = result["intake_result"].fields
    report = {
        "run_id": str(UUID(run.run_id)),
        "company_name": fields["company_name"],
        "state": fields["state"],
        "risk": result["risk_result"].model_dump(),
        "registry_records": [
            asdict(record) for record in result["enrichment_result"].registry_records
        ],
    }
    stage = "scoring-handoff"
    if "recommendation_result" in result:
        report["recommendation"] = result["recommendation_result"].model_dump()
        stage = "recommendation-handoff"
    output = root / "artifacts" / stage / f"{run.run_id}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(output.read_text())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recommendation", action="store_true")
    asyncio.run(main(parser.parse_args().recommendation))
