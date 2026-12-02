"""Semantic retrieval from the insurer's versioned enrichment requirements."""

import json
from pathlib import Path

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.tools import BaseTool, tool
from langchain_core.vectorstores import InMemoryVectorStore

POLICY_ID = "commercial-gl-v1"
POLICY_FILE = Path(__file__).resolve().parents[2] / "data/policy" / f"{POLICY_ID}.json"


def build_policy_search(embeddings: Embeddings) -> BaseTool:
    """Build once per run and reuse the index across cases."""
    clauses = json.loads(POLICY_FILE.read_text())
    documents = [
        Document(page_content=text, metadata={"citation": f"{POLICY_ID}#{section}"})
        for section, text in clauses.items()
    ]
    index = InMemoryVectorStore.from_documents(documents, embeddings)

    @tool(response_format="content_and_artifact")
    def search_policy(query: str):
        """Retrieve insurer evidence requirements using a short English policy question."""
        if not query.strip():
            raise ValueError("A policy question is required")
        passages = [
            {"citation": doc.metadata["citation"], "text": doc.page_content}
            for doc in index.similarity_search(query, k=3)
        ]
        return passages, passages

    return search_policy
