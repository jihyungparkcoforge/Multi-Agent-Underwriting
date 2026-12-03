# Multi-Agent Underwriting

A commercial insurance underwriting lab with four independently testable LLM agents: intake, enrichment, risk scoring, and recommendation. The project uses its own synthetic business applications, local enrichment records, and fictional underwriting rules. The pipeline uses case-scoped shared state, bounded rework, deterministic policy validation, and explicit failure handling. Premium pricing and binding coverage are outside scope.

Standalone PDF intake now validates documents and evidence-linked extraction
through a LangChain agent using Gemini. It chooses between validating a draft
and rejecting the extraction with a reason. A failed validation allows one further turn. A live check with the earlier 13-field schema returned 13/13 matching fields.
The current schema requests 12 fields. This result documents the standalone intake checkpoint. See [PDF intake evidence](docs/evidence/intake-pdf/README.md).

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

The run embeds the insurer's evidence requirements in `src/underwriting/policy.json`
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

Set `GEMINI_API_KEY`, `ANTHROPIC_FOUNDRY_RESOURCE`, `ANTHROPIC_FOUNDRY_API_KEY`
and `FOUNDRY_MODEL` in the local `.env`. From the repository root, run all four stages:

```bash
docker compose up --build --exit-code-from underwriting
```

The CLI assigns the same case UUID to identical PDF bytes evaluated on the same snapshot date.
Each execution gets a fresh run UUID. Repeated referrals reuse the open ticket for that case. Reports include its UUID and SQLite ticket number.
If a stage fails evidence or model validation, the full workflow records the failed stage and reason
in the report, preserves completed stage results, and opens or reuses a human-review ticket.

Edit [config.toml](config.toml) to change the default application filename or the
exact snapshot date used to select and score evidence. Compose mounts this file read-only.
For a single run, pass options to the underwriting service:

```bash
docker compose run --build --rm underwriting --pdf example-repair-shop.pdf
docker compose run --build --rm underwriting --timeout
```

`--date YYYY-MM-DD` requires an evidence snapshot and complete claim ledger on that exact date. The supplied records are dated 2026-12-01.
One-off Compose runs
leave their dependency services available for the next case. Use `docker compose down`
when finished. To inspect CLI options without starting services, run
`docker compose run --build --rm --no-deps underwriting --help`.

The [evaluation case inventory](evaluation/README.md) covers twenty synthetic businesses, including five designated policy edge cases.
Docker renders each business's registry entry and company page from shared layouts and
public profile data. Private claims, financials, and expected outcomes stay outside the search index.

Gemini extracts the application PDF. LangGraph passes the validated company name and
state to Foundry for registry research. Enrichment selects the dated private record
for the matched registry ID. Scoring checks the model-selected risk factors against that
evidence and calculates the score in Python. Recommendation receives the score, activity
classification from the matched record, its source, and unresolved intake issues. The run
saves the matched records, score, decision, ticket ID, and run ID under
`artifacts/recommendation-handoff/`. An interactive terminal shows the decision, score, reason and ticket.
Use `docker compose run -T --rm underwriting` for JSON on stdout. Compose stops the services
when the workflow exits. Set `MOCK_WEB_PORT` to change the search service's host port.
Inside Compose, the enrichment tool queries `http://mock-web:8080/search` and reads
result URLs from the independent `public-site` and `company-site` publishers.
Only the mock service indexes fixture files. The agent accesses publications over HTTP.

Scoring can send a disputed evidence field, source ID and reason back to enrichment. A changed field is scored again. An unchanged field or an exhausted two-recheck budget sends the case to human review. The CLI shows each backward transition as `RECHECK`, and the JSON report lists the requests under `rechecks`.

To enable automatic recovery, set `OPENROUTER_API_KEY` in `.env`. The default model is `anthropic/claude-sonnet-4.6`; set `OPENROUTER_MODEL` to override it.
Choose a deployment that supports PDFs, tool calls, and structured outputs. If a primary model
times out, returns a server error, or rate-limits the request, the CLI prints `FALLBACK` before
sending the affected stage to OpenRouter once. The final JSON records the stage and model.
Validation and policy failures follow the usual review path. The timeout demo disables fallback.

Use `--no-fallback` for benchmark runs.

To capture the run in LangSmith, set `LANGSMITH_TRACING=true` and
`LANGSMITH_API_KEY` in the local `.env` before running Compose. The default
`LANGSMITH_PROJECT` is `multi-agent-underwriting`. Open the `underwriting_pipeline` trace for the printed run ID to inspect all four stages,
their inputs and outputs, durations, and model token usage.

See the [case F failure demonstration](docs/evidence/scoring-timeout/README.md) for the replay command, terminal output, and retry trace.

The [case cost and latency analysis](docs/evidence/cost-latency/README.md) reconciles three completed runs with published model rates and assesses interactive and overnight use.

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
