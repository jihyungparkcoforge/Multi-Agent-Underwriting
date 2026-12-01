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
