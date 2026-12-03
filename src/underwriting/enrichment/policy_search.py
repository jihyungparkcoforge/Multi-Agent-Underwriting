"""Semantic retrieval from the insurer's versioned enrichment requirements."""

import json
import sqlite3
from contextlib import closing
from pathlib import Path

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.tools import BaseTool, tool
from langchain_core.vectorstores import InMemoryVectorStore

from underwriting.policy import active_policy, clause_id

POLICY_CACHE = Path(__file__).resolve().parents[3] / "artifacts" / "policy-embeddings.sqlite3"


class PolicyEmbeddingCache(Embeddings):
    """Persist policy document vectors across runs and embed queries on demand."""

    def __init__(self, provider: Embeddings, model: str, path: Path = POLICY_CACHE):
        self.provider = provider
        self.model = model
        self.path = path

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.path, timeout=60)) as db, db:
            # Serialize cold starts so concurrent cases pay for each clause only once.
            db.execute("BEGIN IMMEDIATE")
            db.execute("""CREATE TABLE IF NOT EXISTS policy_vectors (
                model TEXT NOT NULL, clause TEXT NOT NULL, vector TEXT NOT NULL,
                PRIMARY KEY (model, clause))""")

            vectors = {}
            missing = []
            for clause in dict.fromkeys(texts):
                row = db.execute(
                    "SELECT vector FROM policy_vectors WHERE model = ? AND clause = ?",
                    (self.model, clause),
                ).fetchone()
                if row is None:
                    missing.append(clause)
                else:
                    vectors[clause] = json.loads(row[0])

            if missing:
                batch = self.provider.embed_documents(missing)
                for clause, vector in zip(missing, batch, strict=True):
                    db.execute(
                        "INSERT INTO policy_vectors (model, clause, vector) VALUES (?, ?, ?)",
                        (self.model, clause, json.dumps(vector)),
                    )
                    vectors[clause] = vector

            return [vectors[clause] for clause in texts]

    def embed_query(self, text: str) -> list[float]:
        return self.provider.embed_query(text)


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
