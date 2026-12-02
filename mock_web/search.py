"""Serve a deterministic search index for the lab's independent mock publishers."""

import json
import os
import re
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, quote, urlsplit

from bs4 import BeautifulSoup


@dataclass(frozen=True)
class Publication:
    result: dict[str, str]
    words: set[str]


def index_publications(root: Path, origins: dict[str, str]) -> list[Publication]:
    publications = []
    for publisher, origin in origins.items():
        for path in sorted((root / publisher).glob("*.html")):
            page = BeautifulSoup(path.read_bytes(), "html.parser")
            main = page.select_one("main")
            if main is None or page.title is None:
                raise ValueError(f"Missing publication title or body in {path.name}")
            title = page.title.get_text(" ", strip=True)
            text = main.get_text(" ", strip=True)
            result = {
                "source_id": path.stem,
                "url": f"{origin.rstrip('/')}/{quote(path.name)}",
                "title": title,
                "snippet": text[:200],
                "publisher": publisher,
            }
            words = set(re.findall(r"\w+", f"{title} {text}".casefold()))
            publications.append(Publication(result, words))
    return publications


def search_handler(publications: list[Publication]):
    class SearchHandler(BaseHTTPRequestHandler):
        def do_GET(self):
            url = urlsplit(self.path)
            if url.path != "/search":
                self.send_error(404)
                return
            query = parse_qs(url.query).get("q", [""])[0]
            terms = set(re.findall(r"\w+", query.casefold()))
            ranked = sorted(publications, key=lambda page: len(terms & page.words), reverse=True)
            results = [page.result for page in ranked if terms & page.words]
            body = json.dumps(results).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    return SearchHandler


if __name__ == "__main__":
    origins = {name: os.environ[f"{name.upper()}_ORIGIN"] for name in ("public", "company")}
    publications = index_publications(Path("/publications"), origins)
    with ThreadingHTTPServer(("", 8080), search_handler(publications)) as server:
        server.serve_forever()
