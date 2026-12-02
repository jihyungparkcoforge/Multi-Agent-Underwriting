# Evaluation fixtures

## PDF intake development fixture

`office-services-intake.json` is a manually specified evaluator answer for the one-page
synthetic application in `data/pdf/office-services.pdf`. The PDF was rendered
and visually inspected; each evidence quote was checked against extracted text.
This is a development fixture, not a held-out evaluation or live extraction result.

The expected response includes all 12 requested fields, page references, and short quotes.
The source PDF also declares net income, which is outside the extraction schema.
Unit tests return it from a fake external model to exercise response validation.
The application must never send this answer or the original authoring JSON to a
live model. Live extraction accuracy requires a separate run against the PDF.

The PDF generator is `scripts/build_intake_fixture.py`, using reportlab 4.3.0 as an
authoring-only dependency. Tests consume the committed PDF and do not regenerate
it or require reportlab. The generator contains no expected risk decision.

PDF SHA-256: `97fcd90e417e7db45d7cbd3b00e3d21cc97401188320722beb7d6e9df5617b2f`.

Missing-field and conflict unit tests use alternative scripted responses. They
verify contracts, not grounding in this particular PDF. Separate matching PDF
variants are required before claiming live missing/conflicting-field accuracy.

## Policy cases

The hand-calculated expectations in `policy-cases.json` belong to policy `commercial-gl-v1` and are
not model inputs or Snorkel benchmark answers. Factor order is operating years,
claim count, maximum loss, revenue, and confirmed absent safety controls.

- A: eight years, no claims, USD 750,000 revenue,
  all controls present: 0 points, approve.
- B: three years (5), one claim (10), USD 15,000 paid plus USD 5,000 reserved
  (12), USD 5M revenue (5), one
  confirmed absent control (10): 42 points, escalate.
- C: same numerical factors as A, but verified roofing operations: zero audit
  points and deny because roofing is excluded. Commercial operations alone do
  not cause denial.
- F: reuse A's facts with a persistent risk-call timeout. No accepted score;
  retry then escalate. Failure injection belongs to the runner, not the application.

Cases D, E, G, H, I, J, and K extend the synthetic evaluation set to ten distinct
businesses. F remains reserved for the timeout exercise. The expected scores and
decisions were specified by hand; offline tests check them against the versioned policy.

| Case | Business | Distinguishing evidence | Score | Expected |
|---|---|---|---:|---|
| D | Juniper Stationery | Retail at the inclusive USD 4M revenue boundary | 0 | approve |
| E | Cedar Cycle Repair | One small claim and one absent control | 35 | escalate |
| G | Lakefront Records | New business, USD 8M revenue and one absent control | 30 | escalate |
| H | Harbor Bookshop | Small claim below the referral threshold | 20 | approve |
| I | Mesa Fabrication | Manufacturing exclusion | 5 | deny |
| J | Cascade Outfitters | Permitted retail combined with excluded manufacturing | 15 | deny |
| K | Delta Translation | Activity outside the policy list | 0 | escalate |

Each input PDF is listed in `data/applications.json`. Docker builds two pages per
company from `data/web/publishers.json` and the shared HTML layouts in
`mock_web/templates/`. The New Jersey near-match and regional statistics page
are additional search candidates. Policy labels are kept in this directory.
The ten cases exercise the fictional rules; accuracy on this set measures only
this synthetic sample. Each live evaluation should record its own trace and
compare the returned score, decision and ticket status with the expected outcome.
