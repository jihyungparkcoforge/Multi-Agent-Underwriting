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
from langchain_core.language_models import BaseChatModel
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
    RecommendationResult,
    ScoringResult,
    run_intake_enrichment,
    run_recommendation_workflow,
    run_scoring_workflow,
)

ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Options:
    pdf: str
    date: date
    stage: str
    timeout: bool


def parse_options(
    argv: list[str] | None = None, config_path: Path = ROOT / "config.toml"
) -> Options:
    parser = argparse.ArgumentParser(prog="underwriting", description=__doc__)
    parser.add_argument("--pdf", metavar="FILE.pdf", help="PDF filename in data/pdf")
    parser.add_argument(
        "--date",
        metavar="YYYY-MM-DD",
        type=date.fromisoformat,
        help="Require an evidence snapshot and complete claims ledger for this exact date",
    )
    parser.add_argument(
        "--stage",
        choices=("enrichment", "scoring", "recommendation"),
        default="recommendation",
        help="Last stage to execute (default: recommendation)",
    )
    parser.add_argument(
        "--timeout",
        action="store_true",
        help="Simulate a scoring timeout to demonstrate retries and human referral",
    )
    args = parser.parse_args(argv)
    try:
        defaults = tomllib.loads(config_path.read_text())
        filename = args.pdf if args.pdf is not None else defaults["pdf"]
        cutoff = args.date or defaults["date"]
    except (OSError, KeyError, tomllib.TOMLDecodeError) as exc:
        parser.error(f"Invalid configuration in {config_path}: {exc}")
    if (
        not isinstance(filename, str)
        or Path(filename).name != filename
        or not filename.endswith(".pdf")
    ):
        parser.error("pdf must name a PDF in data/pdf")
    if type(cutoff) is not date:
        parser.error("date must be a TOML date (YYYY-MM-DD)")
    if args.timeout and args.stage != "recommendation":
        parser.error("--timeout requires the recommendation stage")
    return Options(filename, cutoff, args.stage, args.timeout)


class _TimeoutModel(FakeMessagesListChatModel):
    # Inject the SDK timeout at the provider boundary so the real scoring stage is traced.
    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        raise APITimeoutError(request=Request("POST", "https://foundry.test/messages"))


async def _execute(
    options: Options,
    document: PdfDocument,
    case: CaseRun,
    gemini: BaseChatModel,
    foundry: BaseChatModel,
) -> HandoffResult | ScoringResult | RecommendationResult:
    trace: RunnableConfig = {"run_id": UUID(case.run_id), "metadata": {"case_id": case.case_id}}
    intake = partial(pdf_intake_agent, model=gemini)
    enrich = partial(
        enrichment_agent, model=foundry, case_run=case, web_base_url=os.environ["MOCK_WEB_URL"]
    )
    if options.stage == "enrichment":
        return await run_intake_enrichment(
            [document], intake=intake, enrichment=enrich, config=trace
        )

    score_model = _TimeoutModel(responses=[]) if options.timeout else foundry
    score = partial(risk_scoring_agent, model=score_model, case_run=case)
    records = ROOT / "data/enrichment.json"
    if options.stage == "scoring":
        return await run_scoring_workflow(
            [document],
            intake=intake,
            enrichment=enrich,
            scoring=score,
            records_path=records,
            as_of=options.date,
            config=trace,
        )

    return await run_recommendation_workflow(
        [document],
        intake=intake,
        enrichment=enrich,
        scoring=score,
        recommendation=partial(recommendation_agent, model=foundry, case_run=case),
        records_path=records,
        as_of=options.date,
        config=trace,
        case_run=case,
    )


def _write_report(
    case: CaseRun, options: Options, result: HandoffResult | ScoringResult | RecommendationResult
) -> None:
    intake, enrichment = result["intake_result"], result["enrichment_result"]
    fields = intake.fields if intake else {}
    report = {
        "case_id": case.case_id,
        "run_id": str(UUID(case.run_id)),
        "pdf": options.pdf,
        "snapshot_date": options.date.isoformat(),
        "company_name": fields.get("company_name"),
        "state": fields.get("state"),
        "registry_records": [asdict(r) for r in enrichment.registry_records] if enrichment else [],
    }
    if "risk_result" in result:
        risk = result["risk_result"]
        report["risk"] = risk.model_dump() if risk else None
        report["discrepancies"] = (
            [d.model_dump() for d in enrichment.discrepancies] if enrichment else []
        )
    if "recommendation_result" in result:
        report["recommendation"] = result["recommendation_result"].model_dump()
        report["failure"] = result["failure"]

    directory = {
        "enrichment": "handoff",
        "scoring": "scoring-handoff",
        "recommendation": "recommendation-handoff",
    }[options.stage]
    output = case.path.parent / directory / f"{case.run_id}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    content = json.dumps(report, indent=2)
    pending = output.with_suffix(".tmp")
    pending.write_text(content + "\n")
    pending.replace(output)
    print(content)


async def run(options: Options) -> None:
    document = PdfDocument("application", (ROOT / "data/pdf" / options.pdf).read_bytes())
    case = CaseRun.for_application(document.content, options.date, ROOT / "artifacts/cases.sqlite3")
    gemini = create_chat_model()
    try:
        async with reasoning_model() as foundry:
            result = await _execute(options, document, case, gemini, foundry)
            _write_report(case, options, result)
    finally:
        await gemini.aclose()
        wait_for_all_tracers()


def main() -> None:
    asyncio.run(run(parse_options()))
