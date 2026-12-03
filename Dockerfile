FROM ghcr.io/astral-sh/uv:0.9.18-python3.11-bookworm-slim AS base
WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-install-project
COPY src/ src/
COPY scripts/check_scoring_workflow.py scripts/check_intake_enrichment.py scripts/check_pdf_intake.py scripts/check_policy_enrichment.py scripts/try_web_search.py scripts/
COPY data/enrichment.json data/
COPY data/pdf/ data/pdf/
COPY evaluation/office-services-intake.json evaluation/
ENV PYTHONPATH=/app/src PYTHONUNBUFFERED=1

FROM base AS publications
COPY data/web/ /publications/
COPY mock_web/ mock_web/
RUN python -m mock_web.render

FROM nginx:stable-alpine AS public-site
COPY --from=publications /publications/public/ /usr/share/nginx/html/public/
COPY data/web/site.css /usr/share/nginx/html/site.css

FROM nginx:stable-alpine AS company-site
COPY --from=publications /publications/company/ /usr/share/nginx/html/company/
COPY data/web/site.css /usr/share/nginx/html/site.css

FROM publications AS mock-search
CMD ["/app/.venv/bin/python", "-m", "mock_web.search"]

FROM base AS tests
COPY data/applications.json data/
COPY evaluation/check_discrepancy.py evaluation/policy-cases.json evaluation/
COPY mock_web/ mock_web/
RUN uv sync --locked --group dev --no-install-project
COPY tests/ tests/

FROM base AS runtime
CMD ["/app/.venv/bin/python", "scripts/check_scoring_workflow.py", "--recommendation"]
