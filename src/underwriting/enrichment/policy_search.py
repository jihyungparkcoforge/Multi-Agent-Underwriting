"""Semantic retrieval from the insurer's versioned enrichment requirements."""

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.tools import BaseTool, tool
from langchain_core.vectorstores import InMemoryVectorStore

from underwriting.policies import active_policy, clause_id


def build_policy_search(embeddings: Embeddings) -> BaseTool:
    """Build once per run and reuse the index across cases."""
    clauses = active_policy()["requirements"]
    documents = [
        Document(page_content=text, metadata={"citation": clause_id(section)})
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
