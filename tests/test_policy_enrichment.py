import json

import pytest
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage

from underwriting import enrichment
from underwriting.enrichment import policy_search


class PolicyEmbeddings(Embeddings):
    # Replace the paid API with term counts; the real vector store still ranks the clauses.
    def embed_query(self, text):
        return [1.0, float(text.lower().count("inspection")), float(text.lower().count("revenue"))]

    def embed_documents(self, texts):
        return [self.embed_query(text) for text in texts]


class ScriptedChat(FakeMessagesListChatModel):
    # The real agent executes tools; only the provider's decisions are scripted.
    def bind_tools(self, tools, **kwargs):
        return self


@pytest.fixture
def search():
    return policy_search.build_policy_search(PolicyEmbeddings())


def test_search_policy_returns_citable_inspection_clause(search):
    results = search.invoke({"query": "inspection inspection"})

    assert results[0]["citation"] == "commercial-gl-v1#inspections"


def test_search_policy_returns_revenue_clause_for_financial_query(search):
    results = search.invoke({"query": "revenue revenue"})

    assert results[0]["citation"] == "commercial-gl-v1#revenue"


def model_reviewing(status):
    return ScriptedChat(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {"name": "search_policy", "args": {"query": "inspection"}, "id": "lookup"}
                ],
            ),
            AIMessage(
                content=json.dumps(
                    {
                        "status": status,
                        "citation": "commercial-gl-v1#inspections",
                        "reason": "The case file contains no inspection record.",
                    }
                )
            ),
        ]
    )


@pytest.mark.asyncio
async def test_enrichment_marks_missing_inspection_record_unknown(search):
    finding = await enrichment.review_inspections(
        None, model=model_reviewing("unknown"), search=search
    )

    assert finding.status == "unknown"


@pytest.mark.asyncio
async def test_enrichment_rejects_absence_claim_without_evidence(search):
    with pytest.raises(ValueError, match="inspection evidence"):
        await enrichment.review_inspections(None, model=model_reviewing("absent"), search=search)


@pytest.mark.asyncio
async def test_enrichment_rejects_citation_without_searching_policy(search):
    model = model_reviewing("unknown")
    model.responses = model.responses[1:]

    with pytest.raises(ValueError, match="retrieved inspection policy clause"):
        await enrichment.review_inspections(None, model=model, search=search)


def test_policy_search_rejects_whitespace_query(search):
    with pytest.raises(ValueError, match="policy question"):
        search.invoke({"query": "   "})


def test_embeddings_use_configured_model(monkeypatch):
    from underwriting.providers.gemini import create_policy_embeddings

    monkeypatch.setenv("GEMINI_API_KEY", "unit-test-key")
    monkeypatch.setenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001")

    embeddings = create_policy_embeddings()
    try:
        assert embeddings.model == "gemini-embedding-001"
    finally:
        embeddings.client.close()


class _RecordingEmbeddings(PolicyEmbeddings):
    # Record the batches that would be billed by the external embedding provider.
    def __init__(self):
        self.batches = []

    def embed_documents(self, texts):
        self.batches.append(list(texts))
        return super().embed_documents(texts)


@pytest.mark.parametrize(
    ("model", "clauses", "expected_batches"),
    [
        pytest.param("v1", ["inspection"], [], id="reuse-across-runs"),
        pytest.param("v1", ["inspection", "new clause"], [["new clause"]], id="only-new-text"),
        pytest.param("v2", ["inspection"], [["inspection"]], id="new-model"),
    ],
)
def test_policy_cache_embeds_only_missing_clauses(tmp_path, model, clauses, expected_batches):
    path = tmp_path / "embeddings.sqlite3"
    policy_search.PolicyEmbeddingCache(PolicyEmbeddings(), "v1", path).embed_documents(
        ["inspection"]
    )
    provider = _RecordingEmbeddings()

    policy_search.PolicyEmbeddingCache(provider, model, path).embed_documents(clauses)

    assert provider.batches == expected_batches
