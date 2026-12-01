# Multi-Agent Underwriting

A commercial insurance underwriting lab with four independently testable LLM agents: intake, enrichment, risk scoring, and recommendation. The project uses its own synthetic business applications, local enrichment records, and fictional underwriting rules. The pipeline uses case-scoped shared state, bounded rework, deterministic policy validation, and explicit failure handling. Premium pricing and binding coverage are outside scope.

The standalone commercial intake parser and validator now pass all 33 contract tests. The model boundary uses scripted responses in unit tests; a live provider adapter and pipeline orchestration have not been implemented. See [the project plan](plan.md) for the stage contracts, TDD sequence, and evidence requirements, and [the commercial intake evidence](docs/evidence/intake-commercial/README.md) for the preserved red run and subsequent green run. The earlier personal-auto tests and their original log remain documented as superseded development history.

The next design increment changes intake to PDF extraction and enrichment to
simulated web search over synthetic HTML, with separate private records.
[The revised plan](plan.md) defines the user flow, evidence-bearing intake contract,
and planned Docker Compose services. The first PDF contract increment now has a [red-stage test record](docs/evidence/intake-pdf/README.md): 60 expected failures alongside 33 passing legacy tests. PDF behavior and services remain unimplemented. Intake
model selection remains open pending a direct-VLM versus OCR-plus-LLM comparison.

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
