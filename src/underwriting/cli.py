"""Run a commercial underwriting application through the staged workflow."""

import argparse
import asyncio
import json
import os
import sys
import tomllib
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import asdict, dataclass
from datetime import date
from functools import cache, partial
from pathlib import Path
from uuid import UUID

from anthropic import APITimeoutError
from httpx2 import Request
from langchain_core.language_models import BaseChatModel
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.runnables import RunnableConfig
from langchain_core.tracers.langchain import wait_for_all_tracers

from underwriting.case_memory import CaseRun
from underwriting.enrichment import enrichment_agent, review_inspections
from underwriting.enrichment.policy_search import PolicyEmbeddingCache, build_policy_search
from underwriting.intake import pdf_intake_agent
from underwriting.intake.pdf import PdfDocument
from underwriting.progress import TerminalProgress, display_report
from underwriting.providers.fallback import (
    fallback_model_name,
    openrouter_model,
    with_provider_fallback,
)
from underwriting.providers.foundry import reasoning_model
from underwriting.providers.gemini import create_chat_model, create_policy_embeddings
from underwriting.recommendation import recommendation_agent
from underwriting.risk_scoring import risk_scoring_agent
from underwriting.workflow import RecommendationResult, run_recommendation_workflow

ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Options:
    pdf: str
    date: date
    timeout: bool
    fallback: bool = False


def parse_options(
    argv: list[str] | None = None,
    config_path: Path = ROOT / "config.toml",
    *,
    today: Callable[[], date] = date.today,
) -> Options:
    parser = argparse.ArgumentParser(prog="underwriting", description=__doc__)
    parser.add_argument("--pdf", metavar="FILE.pdf", help="PDF filename in data/pdf")
    parser.add_argument(
        "--date",
        metavar="YYYY-MM-DD",
        type=date.fromisoformat,
        help="Underwriting review date (defaults to today unless configured)",
    )
    parser.add_argument(
        "--no-fallback",
        action="store_true",
        help="Disable automatic OpenRouter recovery for this run",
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
        cutoff = args.date if args.date is not None else defaults.get("date")
        if cutoff is None:
            cutoff = today()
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

    configured = bool(os.environ.get("OPENROUTER_API_KEY"))
    return Options(
        filename, cutoff, args.timeout, configured and not args.no_fallback and not args.timeout
    )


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
    switches: list[str],
) -> RecommendationResult:
    trace: RunnableConfig = {
        "run_id": UUID(case.run_id),
        "metadata": {"case_id": case.case_id},
        "callbacks": [TerminalProgress(sys.stderr)],
    }

    def bind(name, stage, model, **settings):
        primary = partial(stage, model=model, **settings)
        if not options.fallback:
            return primary

        def record_switch():
            switches.append(name)
            print(
                f"FALLBACK  {name}  OpenRouter · {fallback_model_name()}",
                file=sys.stderr,
                flush=True,
            )

        async def backup(*args, **kwargs):
            async with openrouter_model() as secondary:
                return await stage(*args, model=secondary, **settings, **kwargs)

        return with_provider_fallback(primary, backup, record_switch)

    intake = bind("intake", pdf_intake_agent, gemini)
    enrich = bind(
        "enrichment",
        enrichment_agent,
        foundry,
        case_run=case,
        web_base_url=os.environ["MOCK_WEB_URL"],
    )
    score_model = _TimeoutModel(responses=[]) if options.timeout else foundry
    score = bind("risk_scoring", risk_scoring_agent, score_model, case_run=case)
    recommend = bind("recommendation", recommendation_agent, foundry, case_run=case)
    records = ROOT / "data/enrichment.json"

    with ExitStack() as resources:

        @cache
        def policy_search():
            embeddings = create_policy_embeddings()
            resources.callback(embeddings.client.close)
            return build_policy_search(PolicyEmbeddingCache(embeddings, embeddings.model))

        async def review(evidence, *, model):
            search = await asyncio.to_thread(policy_search)
            return await review_inspections(evidence, model=model, search=search, case_run=case)

        return await run_recommendation_workflow(
            [document],
            intake=intake,
            enrichment=enrich,
            scoring=score,
            inspection_review=bind("inspection_review", review, foundry),
            recommendation=recommend,
            records_path=records,
            as_of=options.date,
            config=trace,
            case_run=case,
        )


def _write_report(
    case: CaseRun, options: Options, result: RecommendationResult, switches: tuple[str, ...] = ()
) -> None:
    intake, enrichment = result["intake_result"], result["enrichment_result"]
    fields = intake.fields if intake else {}
    risk = result["risk_result"]
    report = {
        "case_id": case.case_id,
        "run_id": str(UUID(case.run_id)),
        "pdf": options.pdf,
        "review_date": options.date.isoformat(),
        "snapshot_date": enrichment.risk_evidence.observed_on.isoformat() if enrichment else None,
        "fallback_enabled": options.fallback,
        "fallback_stages": list(switches),
        "fallback_model": fallback_model_name() if switches else None,
        "company_name": fields.get("company_name"),
        "state": fields.get("state"),
        "registry_records": [asdict(r) for r in enrichment.registry_records] if enrichment else [],
        "inspection_review": enrichment.inspection_review.model_dump()
        if enrichment and enrichment.inspection_review
        else None,
        "risk": risk.model_dump() if risk else None,
        "operations_status": enrichment.operations_status if enrichment else "unverified",
        "operations_agreement": enrichment.agreement.model_dump()
        if enrichment and enrichment.agreement
        else None,
        "discrepancies": [d.model_dump() for d in enrichment.discrepancies] if enrichment else [],
        "recommendation": result["recommendation_result"].model_dump(),
        "failure": result["failure"],
        "rechecks": [r.model_dump() for r in result["rechecks"]],
    }

    output = case.path.parent / "recommendation-handoff" / f"{case.run_id}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    content = json.dumps(report, indent=2)
    pending = output.with_suffix(".tmp")
    pending.write_text(content + "\n")
    pending.replace(output)

    display_report(report, Path("artifacts") / output.parent.name / output.name, sys.stdout)


async def run(options: Options) -> None:
    document = PdfDocument("application", (ROOT / "data/pdf" / options.pdf).read_bytes())
    case = CaseRun.for_application(document.content, options.date, ROOT / "artifacts/cases.sqlite3")
    print(f"Underwriting {options.pdf} · {options.date}", file=sys.stderr, flush=True)

    gemini = create_chat_model()
    try:
        async with reasoning_model() as foundry:
            switches: list[str] = []
            result = await _execute(options, document, case, gemini, foundry, switches)
            _write_report(case, options, result, tuple(switches))
    finally:
        await gemini.aclose()
        wait_for_all_tracers()


def main() -> None:
    asyncio.run(run(parse_options()))
