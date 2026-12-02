"""Shared HTTP fixture for standalone enrichment tests."""

import os
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread

import pytest


@pytest.fixture
def mock_web_url():
    if url := os.environ.get("MOCK_WEB_URL"):
        yield url
        return

    # Serve the same publications as Docker when pytest runs directly on the host.
    directory = Path(__file__).resolve().parents[1] / "data/web"
    handler = partial(SimpleHTTPRequestHandler, directory=str(directory))
    with ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
        thread = Thread(target=server.serve_forever)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}"
        finally:
            server.shutdown()
            thread.join()
