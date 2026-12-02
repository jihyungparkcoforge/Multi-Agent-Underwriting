# PDF Intake: First Red Increment

The design revision in `074cfb3` introduces PDF input. This increment adds a
one-page synthetic PDF and evaluator-only field expectations. The new
`pdf_intake_agent` interface is deliberately unimplemented; only dataclasses,
a provider protocol, and an explicit `NotImplementedError` were added.
The existing structured-input intake implementation and tests remain unchanged.

Run: `uv run --locked pytest -v`.
[Captured output](red-pytest.txt): **60 failed, 33 passed**, pytest exit code 1.
All 60 new failures reach the PDF intake stub, not collection/import errors.
The 33 prior structured-input tests still pass. Ruff lint/format and Pyright pass.

Coverage in this increment: field preservation, PDF-only provider input,
null/issue handling, field types, evidence references/coverage, missing keys,
malformed responses, forbidden identity fields, duplicate issues/document IDs,
and unreadable/empty inputs before provider calls. The PDF was rendered with
Poppler and visually inspected; every expected quote appears in extracted text.

This is not a complete PDF acceptance suite or a live-model demonstration.
Encrypted PDFs, exact byte/page limits, scanned PDFs, summary/reason boundaries,
and dedicated missing/conflicting PDF variants require further test-first
increments. Source grounding cannot be proven by scripted model responses.
Do not connect enrichment until standalone PDF intake and live evidence exist.

## First green increment

The original 93 tests now pass, including all 60 PDF contracts. Implementation
uses pypdf for document validity/page counts and a shared Pydantic extraction
schema, with evidence and issue checks. No live model call is represented by
this result. Limits and provider tests follow as separate increments.

## Gemini adapter and standalone live check

Eight adapter tests were committed red in `aebefcc`; all 101 tests subsequently
passed. Only the SDK network method is replaced in adapter tests. The live check
used the actual Gemini API, `gemini-4-neon`, LOW thinking, an 8192 output-token
limit, a 30-second request timeout, and one SDK attempt (no automatic retry).

On 2026-12-01, the one-page synthetic application produced 13/13 exact field
matches in 11.307 seconds of provider-call time. Usage was 2462 input tokens,
557 response tokens, and 613 thinking tokens. See `gemini-live.json` for the
sanitized output and usage. Quotes match the page when whitespace is normalized.
This is one development-fixture smoke check, not held-out accuracy, an OCR
comparison, total pipeline latency, or a final cost analysis.

Reproduce with `PYTHONPATH=src uv run --locked --env-file .env python
scripts/check_pdf_intake.py`. The script sends only the synthetic PDF, fixed
instructions, and output schema; it reads expected fields only after inference.
Credentials are not printed or saved. Local output lives in ignored `artifacts/`.
A sandbox DNS failure preceded the successful network-enabled run and is not
counted as provider usage. Enrichment remains unconnected.

## Submission limits and final checks

`18729af` records three failing size/page-limit cases and the passing encrypted-PDF
case before the limit implementation. Submissions now allow at most 10 MiB and
10 pages in total. Encrypted documents are rejected; provider calls do not occur
for invalid input. The final run records **105 passing tests** (`final-green.txt`),
with Ruff lint/format checks and Pyright passing. All 13 live quotes were checked
against the PDF text with whitespace normalization. Scanned and conflicting PDF
live checks remain future validation; neither broad accuracy nor OCR superiority
has been established.
