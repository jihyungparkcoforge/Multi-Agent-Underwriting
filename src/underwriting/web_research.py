"""Discover and read publications from the lab's research directory."""

import re
from dataclasses import dataclass
from pathlib import PurePosixPath
from urllib.parse import urljoin, urlsplit

from bs4 import BeautifulSoup
from httpx import AsyncClient
from langchain_core.tools import tool


@dataclass(frozen=True)
class RegistryEntry:
    source_id: str
    registered_name: str
    jurisdiction: str


def build_research_tools(client: AsyncClient):
    # Keep discovered URLs scoped to one application and out of model-supplied arguments.
    discovered: dict[str, str] = {}

    @tool
    async def search_company_sources(query: str) -> list[dict[str, str]]:
        """Search the research directory for registry, company, and industry publications."""
        terms = set(re.findall(r"\w+", query.casefold()))
        response = await client.get("/")
        response.raise_for_status()
        directory = BeautifulSoup(response.text, "html.parser")
        matches = []
        for link in directory.select("main a[href]"):
            url = urljoin(str(response.url), str(link["href"]))
            path = urlsplit(url)
            if (
                path.netloc != urlsplit(str(response.url)).netloc
                or path.scheme != response.url.scheme
            ):
                continue
            source_id = PurePosixPath(path.path).stem
            title = link.get_text(" ", strip=True)
            keywords = set(re.findall(r"\w+", f"{title} {source_id}".casefold()))
            score = len(terms & keywords)
            if score:
                discovered[source_id] = url
                matches.append((score, {"source_id": source_id, "title": title, "url": url}))
        matches.sort(key=lambda match: match[0], reverse=True)
        return [publication for _, publication in matches]

    @tool(response_format="content_and_artifact")
    async def read_source(source_id: str) -> tuple[str, RegistryEntry | None]:
        """Read a publication returned by search_company_sources using its source ID."""
        if source_id not in discovered:
            return "Unknown source ID. Search the directory first.", None
        response = await client.get(discovered[source_id])
        response.raise_for_status()
        page = BeautifulSoup(response.text, "html.parser").select_one("main")
        if page is None:
            raise ValueError("Research publication has no main content")
        text = page.get_text(" ", strip=True)
        fields = {}
        for label in page.select("dl dt"):
            value = label.find_next_sibling("dd")
            if value:
                fields[label.get_text(strip=True)] = value.get_text(" ", strip=True)
        if not response.url.path.startswith("/public/") or not fields.get("Record number"):
            return text, None
        return text, RegistryEntry(source_id, fields["Registered name"], fields["Jurisdiction"])

    return search_company_sources, read_source
