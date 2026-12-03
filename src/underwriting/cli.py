"""Run a commercial underwriting application through the staged workflow."""

import argparse
import asyncio
import json
import os
import tomllib
from dataclasses import asdict, dataclass
from datetime import date
from functools import partial
from pathlib import Path
from uuid import UUID

from anthropic import APITimeoutError
from httpx2 import Request
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.runnables import RunnableConfig
from langchain_core.tracers.langchain import wait_for_all_tracers

from underwriting.case_memory import CaseRun
from underwriting.enrichment import enrichment_agent
from underwriting.intake import pdf_intake_agent
from underwriting.intake.pdf import PdfDocument
from underwriting.providers.foundry import reasoning_model
from underwriting.providers.gemini import create_chat_model
from underwriting.recommendation import recommendation_agent
from underwriting.risk_scoring import risk_scoring_agent
from underwriting.workflow import (
    HandoffResult,
    run_intake_enrichment,
    run_recommendation_workflow,
    run_scoring_workflow,
)

ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Options:
    application: str
    as_of: date
    until: str
    simulate_scoring_timeout: bool


def parse_options(
    argv: list[str] | None = None, config_path: Path = ROOT / "config.toml"
) -> Options:
    parser = argparse.ArgumentParser(prog="underwriting", description=__doc__)
    parser.add_argument("--application", metavar="FILE.pdf", help="PDF filename in data/pdf")
    parser.add_argument(
        "--as-of",
        metavar="YYYY-MM-DD",
        type=date.fromisoformat,
        help="Use evidence available on this date",
    )
    parser.add_argument(
        "--until",
        choices=("enrichment", "scoring", "recommendation"),
        default="recommendation",
        help="Last stage to execute (default: recommendation)",
    )
    parser.add_argument(
        "--simulate-scoring-timeout",
        action="store_true",
        help="Demonstrate scoring retries and human referral in the full workflow",
    )
    args = parser.parse_args(argv)
    try:
        defaults = tomllib.loads(config_path.read_text())
        filename = args.application if args.application is not None else defaults["application"]
        cutoff = args.as_of or defaults["as_of"]
    except (OSError, KeyError, tomllib.TOMLDecodeError) as exc:
        parser.error(f"Invalid configuration in {config_path}: {exc}")
    if (
        not isinstance(filename, str)
        or Path(filename).name != filename
        or not filename.endswith(".pdf")
    ):
        parser.error("application must name a PDF in data/pdf")
    if type(cutoff) is not date:
        parser.error("as_of must be a TOML date (YYYY-MM-DD)")
    if args.simulate_scoring_timeout and args.until != "recommendation":
        parser.error("--simulate-scoring-timeout requires the recommendation stage")
    return Options(filename, cutoff, args.until, args.simulate_scoring_timeout)


def _handoff_report(run: CaseRun, result: HandoffResult) -> dict:
    fields = result["intake_result"].fields
    return {
        "run_id": str(UUID(run.run_id)),
        "company_name": fields["company_name"],
        "state": fields["state"],
        "registry_records": [
            asdict(record) for record in result["enrichment_result"].registry_records
        ],
    }


class _TimeoutModel(FakeMessagesListChatModel):
    # Inject the SDK timeout at the provider boundary so the real scoring stage is traced.
    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        raise APITimeoutError(request=Request("POST", "https://foundry.test/messages"))


async def run(options: Options) -> None:
    document = PdfDocument("application", (ROOT / "data/pdf" / options.application).read_bytes())
    web_url = os.environ["MOCK_WEB_URL"]
    artifacts = ROOT / "artifacts"
    case = CaseRun(path=artifacts / "cases.sqlite3")
    trace: RunnableConfig = {"run_id": UUID(case.run_id), "metadata": {"case_id": case.case_id}}
    gemini = create_chat_model()
    try:
        async with reasoning_model() as foundry:
            intake = partial(pdf_intake_agent, model=gemini)
            enrich = partial(enrichment_agent, model=foundry, case_run=case, web_base_url=web_url)
            if options.until == "enrichment":
                handoff = await run_intake_enrichment(
                    [document], intake=intake, enrichment=enrich, config=trace
                )
                report = _handoff_report(case, handoff)
                directory = "handoff"
            else:
                score_model = (
                    _TimeoutModel(responses=[]) if options.simulate_scoring_timeout else foundry
                )
                score = partial(risk_scoring_agent, model=score_model, case_run=case)
                records = ROOT / "data/enrichment.json"
                if options.until == "scoring":
                    scored = await run_scoring_workflow(
                        [document],
                        intake=intake,
                        enrichment=enrich,
                        scoring=score,
                        records_path=records,
                        as_of=options.as_of,
                        config=trace,
                    )
                    report = _handoff_report(case, scored)
                    risk, enrichment = scored["risk_result"], scored["enrichment_result"]
                    directory = "scoring-handoff"
                else:
                    completed = await run_recommendation_workflow(
                        [document],
                        intake=intake,
                        enrichment=enrich,
                        scoring=score,
                        recommendation=partial(recommendation_agent, model=foundry, case_run=case),
                        records_path=records,
                        as_of=options.as_of,
                        config=trace,
                        case_run=case,
                    )
                    report = _handoff_report(case, completed)
                    report["recommendation"] = completed["recommendation_result"].model_dump()
                    risk, enrichment = completed["risk_result"], completed["enrichment_result"]
                    directory = "recommendation-handoff"
                report["risk"] = risk.model_dump() if risk is not None else None
                report["discrepancies"] = [d.model_dump() for d in enrichment.discrepancies]
    finally:
        await gemini.aclose()
        wait_for_all_tracers()

    output = artifacts / directory / f"{case.run_id}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    content = json.dumps(report, indent=2)
    output.write_text(content + "\n")
    print(content)


def main() -> None:
    asyncio.run(run(parse_options()))
