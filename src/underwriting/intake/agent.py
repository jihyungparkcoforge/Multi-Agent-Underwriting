"""Evidence-grounded PDF intake agent with a bounded Gemini tool loop."""

import hashlib
from collections.abc import Sequence

from langchain.agents import create_agent
from langchain.agents.middleware import ModelCallLimitMiddleware, after_model
from langchain.agents.middleware.model_call_limit import ModelCallLimitState
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.runtime import Runtime
from langsmith import traceable

from underwriting import prompts
from underwriting.intake.pdf import PdfDocument, build_application_message, validate_documents
from underwriting.intake.schema import IntakeValidationError
from underwriting.intake.validation import (
    PdfIntakeResult,
    validate_extraction,
)


@tool(return_direct=True, description=prompts.REJECT_EXTRACTION_DESCRIPTION)
def reject_extraction(reason: str) -> str:
    reason = reason.strip()
    if not reason:
        raise IntakeValidationError("An extraction rejection requires a reason")
    return reason


@after_model(state_schema=ModelCallLimitState)
def prevent_conflicting_intake_actions(state: ModelCallLimitState, runtime: Runtime) -> None:
    reply = state["messages"][-1]
    if isinstance(reply, AIMessage):
        names = {call["name"] for call in reply.tool_calls}
        if {validate_extraction.name, reject_extraction.name} <= names:
            raise IntakeValidationError("Cannot validate and reject an extraction in the same turn")


def _validated_result(messages: Sequence[BaseMessage]) -> PdfIntakeResult:
    for message in messages:
        if not isinstance(message, AIMessage):
            continue
        metadata = message.response_metadata
        reason = metadata.get("finish_reason", metadata.get("stop_reason"))
        if reason is None or reason in ("STOP", "end_turn", "stop_sequence"):
            continue
        if reason == "tool_use" and message.tool_calls:
            continue
        raise IntakeValidationError(f"Intake model did not produce a complete response ({reason})")

    for message in reversed(messages):
        if isinstance(message, ToolMessage):
            if message.name == validate_extraction.name and isinstance(
                message.artifact, PdfIntakeResult
            ):
                return message.artifact
            raise IntakeValidationError(message.text)
    raise IntakeValidationError("Intake ended without a validated extraction")


@traceable(
    name="intake",
    process_inputs=lambda inputs: {
        "documents": [
            {"document_id": doc.document_id, "sha256": hashlib.sha256(doc.content).hexdigest()}
            for doc in inputs["documents"]
        ]
    },
    process_outputs=lambda result: result.as_report() if result is not None else {},
)
async def pdf_intake_agent(
    documents: Sequence[PdfDocument], *, model: BaseChatModel
) -> PdfIntakeResult:
    pages = validate_documents(documents)

    agent = create_agent(
        model,
        tools=[validate_extraction, reject_extraction],
        system_prompt=prompts.INTAKE_EXTRACTION,
        middleware=[prevent_conflicting_intake_actions, ModelCallLimitMiddleware(run_limit=2)],
    )

    state = await agent.ainvoke(
        {"messages": [build_application_message(documents)]},
        config={"configurable": {"submitted_pages": pages}},
    )

    return _validated_result(state["messages"])
