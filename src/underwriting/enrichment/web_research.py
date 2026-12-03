"""Discover and read publications through a web search API."""

from dataclasses import dataclass

from bs4 import BeautifulSoup
from httpx import AsyncClient
from langchain_core.tools import tool


@dataclass(frozen=True)
class RegistryEntry:
    source_id: str
    registered_name: str
    jurisdiction: str


def build_research_tools(client: AsyncClient, *, company_pages: dict[str, str] | None = None):
    # Keep discovered URLs scoped to one application and out of model-supplied arguments.
    discovered: dict[str, dict[str, str]] = {}

    @tool
    async def search_company_sources(query: str) -> list[dict[str, str]]:
        """Search public and company websites for relevant publications."""
        response = await client.get("/search", params={"q": query})
        response.raise_for_status()
        results = response.json()
        discovered.update((result["source_id"], result) for result in results)
        return results

    @tool(response_format="content_and_artifact")
    async def read_source(source_id: str) -> tuple[str, RegistryEntry | None]:
        """Read a publication returned by search_company_sources using its source ID."""
        if source_id not in discovered:
            return "Unknown source ID. Search for the publication first.", None

        source = discovered[source_id]
        response = await client.get(source["url"])
        response.raise_for_status()

        page = BeautifulSoup(response.text, "html.parser").select_one("main")
        if page is None:
            raise ValueError("Research publication has no main content")
        text = page.get_text(" ", strip=True)
        if company_pages is not None and source["publisher"] == "company":
            company_pages[source_id] = text

        fields = {}
        for label in page.select("dl dt"):
            value = label.find_next_sibling("dd")
            if value:
                fields[label.get_text(strip=True)] = value.get_text(" ", strip=True)

        if source["publisher"] != "public" or not fields.get("Record number"):
            return text, None
        return text, RegistryEntry(source_id, fields["Registered name"], fields["Jurisdiction"])

    return search_company_sources, read_source
