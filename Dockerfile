FROM ghcr.io/astral-sh/uv:0.9.18-python3.11-bookworm-slim AS base
WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-install-project
COPY src/ src/
COPY scripts/check_scoring_workflow.py scripts/check_intake_enrichment.py scripts/check_pdf_intake.py scripts/check_policy_enrichment.py scripts/try_web_search.py scripts/
COPY data/enrichment.json data/
COPY data/pdf/office-services.pdf data/pdf/
COPY evaluation/office-services-intake.json evaluation/
ENV PYTHONPATH=/app/src PYTHONUNBUFFERED=1

FROM base AS mock-search
COPY mock_web/ mock_web/
CMD ["/app/.venv/bin/python", "-m", "mock_web.search"]

FROM base AS tests
COPY mock_web/ mock_web/
RUN uv sync --locked --group dev --no-install-project
COPY tests/ tests/

FROM base AS runtime
CMD ["/app/.venv/bin/python", "scripts/check_scoring_workflow.py", "--recommendation"]
