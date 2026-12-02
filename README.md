# Multi-Agent Underwriting

A commercial insurance underwriting lab with four independently testable LLM agents: intake, enrichment, risk scoring, and recommendation. The project uses its own synthetic business applications, local enrichment records, and fictional underwriting rules. The pipeline uses case-scoped shared state, bounded rework, deterministic policy validation, and explicit failure handling. Premium pricing and binding coverage are outside scope.

Standalone PDF intake now validates documents and evidence-linked extraction
through a LangChain agent using Gemini. It chooses between validating a draft
and rejecting the extraction with a reason. A failed validation allows one further turn. A live check with the earlier 13-field schema returned 13/13 matching fields.
The current schema requests 12 fields. This is a development smoke check, not a
benchmark or a completed pipeline. See [PDF intake evidence](docs/evidence/intake-pdf/README.md).

PDF submissions are limited to 10 MiB and 10 pages in total; encrypted or unreadable
PDFs are rejected before calling the model. Set `GEMINI_API_KEY` in the ignored
`.env`; `GEMINI_MODEL` defaults to `gemini-4-neon`. Run the standalone check:

```bash
PYTHONPATH=src uv run --locked --env-file .env python scripts/check_pdf_intake.py
```

The script sends the committed synthetic PDF, writes extraction results and field comparisons under ignored `artifacts/intake/`. It does not send
expected answers. Provider errors are recorded without credential-bearing details.

## Standalone policy enrichment

Run the missing-inspection-record case with the configured Gemini embedding key and Foundry deployment:

```bash
PYTHONPATH=src uv run --locked --env-file .env python scripts/check_policy_enrichment.py
```

The run embeds the insurer's evidence requirements in `src/underwriting/policies/active.json`
once and keeps the index in memory. The enrichment agent queries the index through
`search_policy`. It returns an inspection status, a retrieved clause citation and
a reason. Missing inspection records require an unknown status. Claude on Microsoft Foundry performs the reasoning step. Set
`ANTHROPIC_FOUNDRY_RESOURCE`, `ANTHROPIC_FOUNDRY_API_KEY`, and `FOUNDRY_MODEL` in
the local `.env`. PDF extraction continues to use Gemini. `GEMINI_EMBEDDING_MODEL` selects the remote
embedding deployment used for policy passages and search queries.

## Run the tests with Docker

From the project root, run:

```bash
./scripts/test-docker
```

The script starts Docker Desktop if needed, starts the mock publishers and waits for the search API, and runs
pytest inside an isolated Compose project. The web health check verifies server readiness.
It returns the pytest exit status and removes the test containers and network.
The tests require Docker with Compose and run without API keys.

## Run the lab with Docker Compose

Set `GEMINI_API_KEY` in the local `.env`. From the project root, run:

```bash
docker compose up --build --exit-code-from underwriting
```

Compose serves the synthetic websites, waits for their health check, then runs
the standalone PDF intake check against Gemini. The command stops the services
when intake exits and returns its exit code. The report persists in
`artifacts/intake/gemini-check.json`. During the run, query the synthetic search API at
`http://localhost:8080/search?q=registration`. Set `MOCK_WEB_PORT` to change the host port.
Inside Compose, the enrichment tool queries `http://mock-web:8080/search` and reads
result URLs from the independent `public-site` and `company-site` publishers.
Only the mock service indexes fixture files. The agent accesses publications over HTTP.

To capture the run in LangSmith, set `LANGSMITH_TRACING=true` and
`LANGSMITH_API_KEY` in the local `.env` before running Compose. The default
`LANGSMITH_PROJECT` is `multi-agent-underwriting`. Open the `underwriting_case`
trace to see the intake stage and its Gemini calls, including correction attempts,
latency, and provider-reported token usage. The hosted trace includes model
inputs and outputs for the synthetic application.

The [plan](plan.md) describes the upcoming HTTP search and enrichment handoff.
The current run verifies web readiness and exercises intake independently.

## Assignment and later benchmarking

The [original assignment](docs/assignment.txt) is preserved verbatim for future reference. The required implementation uses project-owned mock data and demonstrates all four stages on at least three applications, followed by a separate retry-then-escalate failure demonstration.

Snorkel UNDERWRITE is reserved for a later comparison in the ignored `bench/` directory. Its tasks and labels do not define the assignment's business policy or agent contracts. Before that experiment, verify access to the original tools, guidelines, and evaluation protocol. Do not describe an adapted experiment as a reproduction of the published benchmark.

## Development environment

Use Python 3.11 and uv. CI uses uv 0.6.14, matching the initial lockfile-generation environment.

```bash
uv sync --locked
```

Commit `pyproject.toml`, `uv.lock`, and `.python-version` together when changing the environment. The local `.venv` directory is ignored. Add dependencies through `uv add` or `uv add --dev`; add provider/runtime dependencies when the corresponding stage needs them.

Live model configuration is not required for setup or deterministic unit tests. `.env.example` documents the planned deployment setting; store actual values and provider credentials in an ignored local `.env` file when implementing the integration.

## Test-driven development

For each stage, write a focused test, observe its expected failure, implement the behavior, and refactor after the test passes. Preserve separate test and implementation commits. Confirm standalone agent behavior before connecting stages, and capture the two-agent handoff and trace before adding the remaining agents.

Once Python source and tests have been introduced, run:

```bash
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked pyright
uv run --locked pytest -v
```

Optional coverage reporting after implementation:

```bash
uv run --locked pytest --cov=src --cov-report=term-missing
```

Unit tests use controlled external responses; live model checks are separate evidence and do not run in the default CI job.

## Initial CI behavior

During the design/setup stage, CI installs locked dependencies and checks the commit for whitespace problems. It explicitly reports that code checks and pytest were skipped because there are no committed Python files. This is environment validation, not evidence of passing agent tests.

As soon as any Python file is committed, CI runs lint, formatting, type checks, and pytest. An empty test suite is then a failure; pytest's no-tests exit code is not suppressed. Merge completed stages only after required checks pass.

## Repository hygiene

Keep local credentials, virtual environments, caches, coverage reports, and raw run artifacts out of Git. Use `artifacts/`, `logs/`, or `traces/` for local generated output. Keep benchmark downloads, runners, and comparison results in the ignored `bench/` directory. Review evidence for credentials before publishing selected logs or screenshots under `docs/evidence/`.

Mock JSON datasets, shared Markdown/PDF documents, and curated evidence remain trackable. The ignore rules deliberately avoid blanket exclusions for JSON, JSONL, or PDF files. Ignoring a file does not remove it from Git if it has already been tracked.
