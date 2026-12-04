# Multi-Agent Underwriting

This lab evaluates commercial general liability applications against a fictional underwriting policy. It reads an application PDF, verifies the business against public and private records, calculates a risk score, and recommends approval, denial, or human review. Referrals open a ticket in SQLite. The [case inventory](evaluation/README.md) covers 20 synthetic businesses.

## Architecture

LangGraph keeps one in-memory case record per application. The four stages update that record as the case moves from a submitted PDF to a disposition. SQLite retains human-review tickets after the run.

![Underwriting workflow showing evidence sources, extraction correction, scoring retries, and referral tickets.](docs/architecture/workflow.svg)

Intake and enrichment use tools to validate the PDF extraction and research the business. After matching the dated company record, enrichment searches the insurer’s policy for its inspection requirement. The verified finding and clause citation accompany the evidence sent to scoring and appear in the JSON report. Scoring and recommendation each make one structured Claude call on the normal path. Python checks the selected risk factors, calculates the score, and validates the proposed decision against the verified activity and outstanding issues. An unverified or conflicting comparison between the PDF and the company website requires human review unless verified excluded operations already require denial. If scoring exhausts its retries, the recommendation node opens a ticket directly and records the failure reason. [Workflow implementation](src/underwriting/workflow.py) · [Underwriting policy](src/underwriting/policy.json)

Policy clause embeddings are cached by model and exact clause text in `artifacts/policy-embeddings.sqlite3`, which persists across Docker runs. Each search embeds its query and ranks the current policy clauses in memory.

Scoring can send a disputed evidence field, source ID and reason back to enrichment. A changed field is scored again. An unchanged field or an exhausted two-recheck budget sends the case to human review. The CLI shows each backward transition as `RECHECK`, and the JSON report lists the requests under `rechecks`.

For example, the roofing application scored zero and was denied because the policy excludes roofing. The repair shop scored 42 and went to human review. Both decisions can be inspected in the [recorded application runs](docs/evidence/four-stage/README.md).

## Run an application

Install Docker with Compose. In the repository root, create a local `.env` from [.env.example](.env.example) and set the following values:

| Variable | Value |
| --- | --- |
| `GEMINI_API_KEY` | Gemini API key for PDF intake and policy embeddings |
| `ANTHROPIC_FOUNDRY_RESOURCE` | Microsoft Foundry resource name |
| `ANTHROPIC_FOUNDRY_API_KEY` | API key for that resource |
| `FOUNDRY_MODEL` | Claude deployment name in Foundry |

Run the office-services example using the date covered by the sample claims ledger:

```bash
docker compose run --build --rm underwriting --date 2026-12-01
```

An interactive terminal shows the decision, verified score, reason and review ticket. Use `docker compose run -T --rm underwriting` for JSON on stdout. Each run also saves its JSON report to `artifacts/recommendation-handoff/<run_id>.json`. The report includes the matched business, risk score, decision, reason, and ticket ID when human review is required. Tickets are stored in `artifacts/cases.sqlite3`.

The CLI assigns the same case UUID to identical PDF bytes evaluated on the same review date.
Each execution gets a fresh run UUID. Repeated referrals reuse the open ticket for that case. Reports include its UUID and SQLite ticket number.
If a stage fails evidence or model validation, the full workflow records the failed stage and reason
in the report, preserves completed stage results, and opens or reuses a human-review ticket.

## Choose a case

[config.toml](config.toml) sets the default PDF. Without a date override, the CLI reviews the case as of today. The PDF stays as submitted. To replay a historical case, pass its review date:

```bash
docker compose run --build --rm underwriting --pdf example-repair-shop.pdf --date 2026-12-01
```

| Option | Effect |
| --- | --- |
| `--pdf FILE.pdf` | Read a file by name from [data/pdf](data/pdf/). |
| `--date YYYY-MM-DD` | Use the latest matched snapshot on or before this review date. Claims must be complete through the review date. The sample ledgers end on 2026-12-01, so later reviews require updated claims data or human review. |
| `--no-fallback` | Disable automatic OpenRouter recovery for this run. Use for benchmarks. |
| `--timeout` | Simulate a persistent scoring timeout in the full workflow. After three failed attempts, the case goes to human review. |

To enable automatic recovery, set `OPENROUTER_API_KEY` in `.env`. Model defaults are in the `[models]` section of [config.toml](config.toml). A nonempty environment setting overrides the corresponding model.
Choose a deployment that supports PDFs, tool calls, and structured outputs. If a primary model
times out, returns a server error, or rate-limits the request, the CLI prints `FALLBACK` before
sending the affected stage to OpenRouter once. The final JSON records the stage and model.
The case shares a 120-second budget across stages, retries, and fallback calls. On expiry the workflow refers the case. Configure the budget with `timeout_seconds.case` in `config.toml`. Validation and policy failures follow the usual review path. The timeout demo disables fallback.

One-off runs keep the search service and publishers available for the next application. Run `docker compose down` when finished.

## Tracing and tests

To trace a live case, set `LANGSMITH_TRACING=true` and `LANGSMITH_API_KEY` in `.env`. Find the printed run ID in the LangSmith project `multi-agent-underwriting` to inspect stage inputs, outputs, durations, and model token usage. The lab includes a [cost and latency analysis](docs/evidence/cost-latency/README.md) and a [timeout replay with terminal output](docs/evidence/scoring-timeout/README.md).

Run the full test suite, including the Docker-hosted search service, without provider credentials:

```bash
./scripts/test-docker
```

For fast local tests with Python 3.11 and uv:

```bash
uv run --locked pytest -m "not slow"
```
