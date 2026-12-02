"""Search synthetic public sources and verify company identity."""

import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from xml.etree import ElementTree

WEB_ROOT = Path(__file__).resolve().parents[2] / "data/mock/web"


@dataclass(frozen=True)
class BusinessIdentity:
    company_name: str
    state: str


@dataclass(frozen=True)
class SourceRecord:
    source_id: str
    identity: BusinessIdentity


def matching_sources(
    applicant: BusinessIdentity, candidates: Sequence[SourceRecord]
) -> tuple[SourceRecord, ...]:
    """Select registry records matching both declared name and jurisdiction."""
    return tuple(record for record in candidates if record.identity == applicant)


@dataclass(frozen=True)
class SearchResult:
    source_id: str
    title: str
    url: str
    snippet: str


def search_company_sources(query: str) -> list[SearchResult]:
    """Rank the local catalog by distinct matching words, breaking ties by source ID."""
    terms = set(re.findall(r"\w+", query.casefold()))
    matches: list[tuple[int, SearchResult]] = []
    for path in WEB_ROOT.glob("*/*.html"):
        page = ElementTree.parse(path)
        title = page.findtext("head/title", default="")
        snippet = page.findtext("body/p", default="")
        words = re.findall(r"\w+", f"{title} {snippet}".casefold())
        score = len(terms.intersection(words))
        if score:
            url = f"http://mock-web/{path.relative_to(WEB_ROOT).as_posix()}"
            matches.append((score, SearchResult(path.stem, title, url, snippet)))

    matches.sort(key=lambda match: (-match[0], match[1].source_id))
    return [result for _, result in matches]
