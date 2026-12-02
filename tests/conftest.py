"""Shared HTTP fixtures for standalone enrichment tests."""

import os
from contextlib import contextmanager
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread

import pytest

from mock_web.search import index_publications, search_handler


@contextmanager
def _serve(handler):
    with ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
        thread = Thread(target=server.serve_forever)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}"
        finally:
            server.shutdown()
            thread.join()


@pytest.fixture(scope="session")
def mock_web_url():
    if url := os.environ.get("MOCK_WEB_URL"):
        yield url
        return

    # Run the same search API locally, with each publisher on an independent HTTP origin.
    root = Path(__file__).resolve().parents[1] / "data/web"
    with (
        _serve(partial(SimpleHTTPRequestHandler, directory=str(root / "company"))) as company,
        _serve(partial(SimpleHTTPRequestHandler, directory=str(root / "public"))) as public,
    ):
        publications = index_publications(root, {"company": company, "public": public})
        with _serve(search_handler(publications)) as search:
            yield search
