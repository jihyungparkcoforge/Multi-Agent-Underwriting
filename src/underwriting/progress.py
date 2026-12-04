"""Display live LangGraph stage and tool events on the CLI's diagnostic stream."""

import json
import os
from pathlib import Path
from textwrap import fill
from time import monotonic
from typing import TextIO
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler

STAGES = {
    "intake": "Intake",
    "enrichment": "Enrichment",
    "risk_scoring": "Risk scoring",
    "recommendation": "Recommendation",
    "human_review": "Human review",
}
COLORS = {"RUN": "36", "TOOL": "34", "DONE": "32", "REVIEW": "33", "FAILED": "31", "RECHECK": "33"}


def _use_color(stream: TextIO) -> bool:
    return stream.isatty() and "NO_COLOR" not in os.environ and os.getenv("TERM") != "dumb"


def display_report(report: dict, output: Path, stream: TextIO) -> None:
    if not stream.isatty():
        print(json.dumps(report, indent=2), file=stream)
        return

    decision = report["recommendation"]
    label, color = {
        "approve": ("APPROVED", "32"),
        "deny": ("DENIED", "31"),
        "escalate": ("HUMAN REVIEW", "33"),
    }[decision["decision"]]
    if _use_color(stream):
        label = f"\033[1;{color}m{label}\033[0m"

    risk = report["risk"]
    rows = [
        ("Applicant", report["company_name"] or report["pdf"]),
        ("Review date", report.get("review_date", report["snapshot_date"])),
        ("Evidence date", report["snapshot_date"] or "No matched snapshot"),
        ("Risk score", str(risk["score"]) if risk else "No verified score"),
    ]
    if risk:
        rows.append(("Score basis", risk["reason"]))
    rows.append(("Decision basis", decision["reason"]))
    if ticket := decision.get("ticket_id"):
        rows.append(("Ticket", f"#{ticket}  {decision['ticket_uuid']}"))
    for request in report["rechecks"]:
        rows.append(
            ("Recheck", f"{request['field']} · {request['source_id']} · {request['reason']}")
        )
    rows.append(("Report", str(output)))

    print(f"\nUnderwriting decision   {label}", file=stream)
    label_width = max(len(key) for key, _ in rows)
    for key, value in rows:
        plain = "".join(ch if ch.isprintable() else " " for ch in value)
        print(
            fill(
                plain,
                width=88,
                initial_indent=f"  {key:<{label_width}} ",
                subsequent_indent=" " * (label_width + 3),
                break_long_words=False,
                break_on_hyphens=False,
            ),
            file=stream,
        )


class TerminalProgress(BaseCallbackHandler):
    run_inline = True

    def __init__(self, stream: TextIO):
        self.stream = stream
        self.color = _use_color(stream)
        self.active: dict[UUID, tuple[str, float]] = {}

    def _line(self, status: str, stage: str, detail: str = "") -> None:
        label = f"\033[{COLORS[status]}m{status}\033[0m" if self.color else status
        print("  ".join(filter(None, (label, stage, detail))), file=self.stream, flush=True)

    def on_chain_start(self, serialized, inputs, *, run_id, name=None, metadata=None, **kwargs):
        if name in STAGES and (metadata or {}).get("langgraph_node") == name:
            stage = STAGES[name]
            self.active[run_id] = stage, monotonic()
            self._line("RUN", stage)

    def on_tool_start(self, serialized, input_str, **kwargs):
        self._line("TOOL", serialized.get("name", "tool"))

    def on_chain_end(self, outputs, *, run_id, **kwargs):
        started = self.active.pop(run_id, None)
        if started is None:
            return
        stage, start = started
        duration = f"{monotonic() - start:.1f}s"
        if failure := outputs.get("failure"):
            self._line("FAILED", stage, f"{failure['reason']}  ({duration})")
            return
        if request := outputs.get("pending_recheck"):
            self._line("RECHECK", stage, f"{request.field} → Enrichment · {request.reason}")
            return
        status = "DONE"
        detail = ""
        if intake := outputs.get("intake_result"):
            detail = str(intake.fields.get("company_name") or "")
        elif enrichment := outputs.get("enrichment_result"):
            detail = f"registry matches: {len(enrichment.registry_records)}"
        elif risk := outputs.get("risk_result"):
            detail = f"score {risk.score}"
        elif decision := outputs.get("recommendation_result"):
            detail = decision.decision
            if decision.ticket_id is not None:
                status, detail = "REVIEW", f"{detail} · ticket #{decision.ticket_id}"
        self._line(status, stage, f"{detail}  ({duration})".strip())

    def on_chain_error(self, error, *, run_id, **kwargs):
        if started := self.active.pop(run_id, None):
            self._line("FAILED", started[0], type(error).__name__)
