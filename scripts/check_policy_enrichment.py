"""Review missing inspection evidence with Foundry Claude and Gemini embeddings."""

import asyncio

from underwriting.enrichment import review_inspections
from underwriting.enrichment.policy_search import PolicyEmbeddingCache, build_policy_search
from underwriting.providers.foundry import reasoning_model
from underwriting.providers.gemini import create_policy_embeddings


async def main() -> None:
    embeddings = create_policy_embeddings()
    try:
        search = build_policy_search(PolicyEmbeddingCache(embeddings, embeddings.model))
        async with reasoning_model() as model:
            finding = await review_inspections(None, model=model, search=search)
        print(finding.model_dump_json(indent=2))
    finally:
        embeddings.client.close()


if __name__ == "__main__":
    asyncio.run(main())
