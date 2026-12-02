"""Try the enrichment search and reading tools interactively."""

import asyncio
import os

from httpx import AsyncClient

from underwriting.enrichment.web_research import build_research_tools


async def main() -> None:
    async with AsyncClient(base_url=os.environ["MOCK_WEB_URL"], timeout=10) as client:
        search, read = build_research_tools(client)
        query = (
            input("Search query [Example Office Services]: ").strip() or "Example Office Services"
        )
        results = await search.ainvoke({"query": query})
        if not results:
            print("No matching publications.")
            return
        for number, result in enumerate(results, start=1):
            print(f"{number}. {result['title']}\n   {result['url']}\n   {result['snippet']}")
        choices = {str(i): result for i, result in enumerate(results, start=1)}
        while selection := input("Read result number (Enter to finish): ").strip():
            if selection in choices:
                print(await read.ainvoke({"source_id": choices[selection]["source_id"]}))
            else:
                print(f"Choose a number from 1 to {len(results)}.")


if __name__ == "__main__":
    asyncio.run(main())
