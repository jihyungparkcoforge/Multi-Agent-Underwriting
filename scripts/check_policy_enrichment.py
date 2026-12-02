"""Run the standalone missing-inspection-record case against Gemini."""

import asyncio

from underwriting.enrichment import review_inspections
from underwriting.gemini import create_chat_model, create_policy_embeddings
from underwriting.policy_search import build_policy_search


async def main() -> None:
    model = create_chat_model()
    embeddings = create_policy_embeddings()
    try:
        search = build_policy_search(embeddings)
        finding = await review_inspections(None, model=model, search=search)
        print(finding.model_dump_json(indent=2))
    finally:
        embeddings.client.close()
        await model.aclose()


if __name__ == "__main__":
    asyncio.run(main())
