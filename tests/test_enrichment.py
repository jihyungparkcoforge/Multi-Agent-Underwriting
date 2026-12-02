"""Standalone enrichment evidence selection before connecting intake."""

import os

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


@pytest.mark.asyncio
async def test_enrichment_agent_returns_only_applicants_registry_record_for_same_name_businesses(
    registry_research_model,
):
    result = await enrichment.enrichment_agent(
        APPLICANT,
        model=registry_research_model,
        web_base_url=os.environ.get("MOCK_WEB_URL", "http://mock-web"),
    )

    assert [record.source_id for record in result.registry_records] == [
        "registry-ny-example-office-services"
    ]
