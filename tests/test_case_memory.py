from pathlib import Path

import pytest
from langchain_core.messages import AIMessage

from underwriting.case_memory import CaseRun


@pytest.fixture
def run(tmp_path: Path):
    return CaseRun("case-A", "run-1", tmp_path / "cases.sqlite")


def _reply():
    # Reproduce Foundry's block shapes without calling the provider.
    return AIMessage(
        id="msg-1",
        content=[
            {
                "type": "thinking",
                "thinking": "Registry jurisdiction matches.",
                "signature": "opaque",
            },
            {"type": "thinking", "thinking": "", "signature": "empty"},
            {"type": "redacted_thinking", "data": "redacted"},
            {"type": "text", "text": "Final answer"},
        ],
    )


def test_search_summaries_returns_only_display_text(run):
    run.save_messages("enrichment", [_reply()])

    result = run.search_tool().invoke({"query": "JURISDICTION"})

    assert result == [{"stage": "enrichment", "summary": "Registry jurisdiction matches."}]


@pytest.mark.parametrize(
    ("case_id", "run_id"),
    [("case-B", "run-1"), ("case-A", "run-2")],
    ids=["different-case", "different-run"],
)
def test_search_summaries_isolates_case_and_run(run, case_id, run_id):
    run.save_messages("enrichment", [_reply()])
    other = CaseRun(case_id, run_id, run.path)

    assert other.search_tool().invoke({"query": ""}) == []


def test_saving_same_provider_message_twice_keeps_one_summary(run):
    run.save_messages("risk", [_reply()])

    run.save_messages("risk", [_reply()])

    assert len(run.search_tool().invoke({"query": ""})) == 1


def test_same_document_and_date_have_stable_case_identity(tmp_path):
    from datetime import date

    first = CaseRun.for_application(b"pdf", date(2026, 12, 1), tmp_path / "db")
    replay = CaseRun.for_application(b"pdf", date(2026, 12, 1), tmp_path / "db")

    assert replay.case_id == first.case_id


def test_plain_text_content_block_is_not_saved_as_display_summary(run):
    message = AIMessage(content=["Only a final answer."])

    run.save_messages("enrichment", [message])

    assert run.search_tool().invoke({"query": ""}) == []
