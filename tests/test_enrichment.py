"""Standalone enrichment evidence selection before connecting intake."""

import httpx
import pytest
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage

from underwriting import enrichment
from underwriting.enrichment import BusinessIdentity, SourceRecord, matching_sources

APPLICANT = BusinessIdentity("Example Office Services", "New York")


def test_matching_sources_accepts_registry_record_for_applicant():
    record = SourceRecord("registry-ny", APPLICANT)

    accepted = matching_sources(APPLICANT, [record])

    assert accepted == (record,)


def test_matching_sources_excludes_same_name_registry_record_from_another_state():
    other = SourceRecord("registry-nj", BusinessIdentity("Example Office Services", "New Jersey"))

    accepted = matching_sources(APPLICANT, [other])

    assert accepted == ()


def test_matching_sources_excludes_another_company_registered_in_same_state():
    other = SourceRecord("registry-repair", BusinessIdentity("Example Repair Shop", "New York"))

    accepted = matching_sources(APPLICANT, [other])

    assert accepted == ()


def test_matching_sources_keeps_only_applicant_record_among_similar_candidates():
    local = SourceRecord("registry-ny", APPLICANT)
    other = SourceRecord("registry-nj", BusinessIdentity("Example Office Services", "New Jersey"))

    accepted = matching_sources(APPLICANT, [other, local])

    assert accepted == (local,)


def test_matching_sources_returns_no_evidence_when_search_has_no_candidates():
    assert matching_sources(APPLICANT, []) == ()


class RegistryResearchChat(FakeMessagesListChatModel):
    def bind_tools(self, tools, **kwargs):
        return self


@pytest.fixture
def registry_research_model():
    # Script the model's research steps. The agent still searches and reads the mock web over HTTP.
    return RegistryResearchChat(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "search_company_sources",
                        "args": {"query": APPLICANT.company_name},
                        "id": "search",
                    }
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {"name": "read_source", "args": {"source_id": source_id}, "id": source_id}
                    for source_id in (
                        "registry-nj-example-office-services",
                        "registry-ny-example-office-services",
                    )
                ],
            ),
            AIMessage(content="Registry research complete."),
        ]
    )


@pytest.mark.slow
@pytest.mark.asyncio
async def test_enrichment_agent_returns_only_applicants_registry_record_for_same_name_businesses(
    registry_research_model,
    mock_web_url,
):
    result = await enrichment.enrichment_agent(
        APPLICANT,
        model=registry_research_model,
        web_base_url=mock_web_url,
    )

    assert [record.source_id for record in result.registry_records] == [
        "registry-ny-example-office-services"
    ]


@pytest.fixture
def registry_transport():
    # Serve two same-name registrations in memory so the agent must select by jurisdiction.
    states = {
        "registry-nj-example-office-services": "New Jersey",
        "registry-ny-example-office-services": "New York",
    }

    def respond(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/search":
            return httpx.Response(
                200,
                json=[
                    {"source_id": key, "publisher": "public", "url": f"https://registry.test/{key}"}
                    for key in states
                ],
            )
        key = request.url.path.lstrip("/")
        return httpx.Response(
            200,
            text=f"""<main><dl>
            <dt>Record number</dt><dd>{key}</dd>
            <dt>Registered name</dt><dd>{APPLICANT.company_name}</dd>
            <dt>Jurisdiction</dt><dd>{states[key]}</dd></dl></main>""",
        )

    return httpx.MockTransport(respond)


@pytest.mark.asyncio
async def test_enrichment_agent_same_name_registrations_keeps_matching_state(
    registry_research_model, registry_transport
):
    result = await enrichment.enrichment_agent(
        APPLICANT,
        model=registry_research_model,
        web_base_url="https://search.test",
        transport=registry_transport,
    )

    assert result.registry_records == (
        SourceRecord("registry-ny-example-office-services", APPLICANT),
    )


@pytest.fixture
def cascade_research_model():
    # Script Foundry's tool choices while the agent reads the real Docker-hosted company page.
    def call(name, **args):
        return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": name}])

    return RegistryResearchChat(
        responses=[
            call("search_company_sources", query="Cascade Outfitters"),
            call("read_source", source_id="cascade-outfitters-website"),
            call(
                "record_operations_discrepancy",
                activity="manufacturing",
                affirmed_by="application",
                document_id="application",
                page=1,
                application_quote="manufactures custom aluminum pack frames",
                website_id="cascade-outfitters-website",
                website_quote="all pack frames are bought finished from suppliers",
            ),
            AIMessage(content="Review complete."),
        ]
    )


@pytest.mark.slow
@pytest.mark.asyncio
async def test_enrichment_reports_j_disagreement_between_application_and_read_website(
    cascade_research_model,
    mock_web_url,
):
    import json
    from pathlib import Path

    from evaluation.check_discrepancy import matches_discrepancy
    from underwriting.intake.validation import FieldEvidence

    root = Path(__file__).resolve().parents[1]
    cases = json.loads((root / "evaluation/policy-cases.json").read_text())["cases"]
    expected = next(c["expected_discrepancy"] for c in cases if c["company_id"] == "J")
    applications = json.loads((root / "data/applications.json").read_text())
    row = next(r for r in applications if r["company_id"] == "J")
    citation = FieldEvidence("company_description", "application", 1, row["company_description"])
    applicant = BusinessIdentity(row["company_name"], row["state"], (citation,))

    result = await enrichment.enrichment_agent(
        applicant, model=cascade_research_model, web_base_url=mock_web_url
    )

    assert matches_discrepancy([d.model_dump() for d in result.discrepancies], expected)


def test_ambiguous_registrations_block_private_record_attachment(tmp_path):
    from datetime import date

    from underwriting.enrichment.records import attach_scoring_evidence

    candidates = (SourceRecord("registry-1", APPLICANT), SourceRecord("registry-2", APPLICANT))
    research = enrichment.EnrichmentResult(candidates)

    with pytest.raises(ValueError, match="one verified registry identity"):
        attach_scoring_evidence(APPLICANT, research, tmp_path / "records.json", date(2026, 12, 1))


@pytest.mark.asyncio
async def test_read_source_rejects_page_without_publication_body():
    from underwriting.enrichment.web_research import build_research_tools

    # Serve a discoverable publication whose HTTP response is only an error-page shell.
    def serve(request):
        if request.url.path == "/search":
            return httpx.Response(
                200,
                json=[
                    {"source_id": "r1", "publisher": "public", "url": "https://registry.test/r1"}
                ],
            )
        return httpx.Response(200, text="<html><title>Unavailable</title></html>")

    async with httpx.AsyncClient(
        base_url="https://registry.test", transport=httpx.MockTransport(serve)
    ) as client:
        search, read = build_research_tools(client)
        await search.ainvoke({"query": "registration"})

        with pytest.raises(ValueError, match="no main content"):
            await read.ainvoke({"source_id": "r1"})


@pytest.mark.asyncio
async def test_recheck_details_reach_enrichment_model(registry_transport):
    from langchain_core.messages import HumanMessage

    from underwriting.intake.validation import FieldEvidence
    from underwriting.rework import EvidenceRecheck

    prompts = []

    class PromptRecorder(RegistryResearchChat):
        # Record the actual human message that the agent sends at the provider boundary.
        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            prompts.extend(m.text for m in messages if isinstance(m, HumanMessage))
            return super()._generate(messages, stop, run_manager, **kwargs)

    recheck = EvidenceRecheck(field="financials", source_id="ledger-A", reason="Verify revenue.")
    applicant = BusinessIdentity(
        APPLICANT.company_name,
        APPLICANT.state,
        (FieldEvidence("company_description", "application", 1, "Services"),),
        recheck,
    )
    model = PromptRecorder(responses=[AIMessage(content="Done.")])

    await enrichment.enrichment_agent(
        applicant, model=model, web_base_url="https://registry.test", transport=registry_transport
    )

    assert recheck.model_dump_json() in prompts[0]


@pytest.mark.asyncio
async def test_read_source_rejects_undiscovered_id(registry_transport):
    from underwriting.enrichment.web_research import build_research_tools

    async with httpx.AsyncClient(
        base_url="https://registry.test", transport=registry_transport
    ) as client:
        _, read = build_research_tools(client)

        result = await read.ainvoke({"source_id": "never-discovered"})

    assert result == "Unknown source ID. Search for the publication first."


@pytest.mark.asyncio
async def test_read_company_page_retains_text_for_quote_verification():
    from underwriting.enrichment.web_research import build_research_tools

    # The HTTP transport serves a search listing and its linked company publication.
    def serve(request):
        if request.url.path == "/search":
            return httpx.Response(
                200,
                json=[
                    {
                        "source_id": "company-a",
                        "publisher": "company",
                        "url": "https://registry.test/a",
                    }
                ],
            )
        return httpx.Response(200, text="<main>Example Services operates in New York.</main>")

    pages = {}
    async with httpx.AsyncClient(
        base_url="https://registry.test", transport=httpx.MockTransport(serve)
    ) as client:
        search, read = build_research_tools(client, company_pages=pages)
        await search.ainvoke({"query": "Example Services"})

        await read.ainvoke({"source_id": "company-a"})

    assert pages == {"company-a": "Example Services operates in New York."}
