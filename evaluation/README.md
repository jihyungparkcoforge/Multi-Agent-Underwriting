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

Cases L through U bring the corpus to twenty companies. They use the filing-extract
registry layout and the customer FAQ website layout. The first ten retain their
original registry and company layouts.

| Case | Business | Score | Expected |
|---|---|---:|---|
| L | Alder Paper Goods | 15 | approve |
| M | Granite Pump Service | 35 | escalate |
| N | Prairie Filing Bureau | 5 | approve |
| O | Flint Machine Works | 25 | deny |
| P | Pine Harbor Market | 20 | approve |
| Q | Summit Copier Repair | 45 | escalate |
| R | Valley Structural Builders | 10 | deny |
| S | Beacon Desktop Support | 15 | approve |
| T | Red Bluff Demolition | 20 | deny |
| U | Birch Instrument Repair | 30 | escalate |

### Five designated edge cases

| Case | Policy boundary | Expected behavior |
|---|---|---|
| D | Exactly USD 4 million in annual revenue | The inclusive first revenue band contributes zero points. |
| G | Exactly 30 risk points | A permitted business at the threshold goes to human review. |
| J | Retail and manufacturing in the same verified record | The manufacturing exclusion takes precedence. |
| K | Unlisted translation activity with zero points | The unknown activity requires human review. |
| L | Claims one day before and exactly on the three-year window start | Exclude the USD 80,000 loss on Nov 30, 2023. Include the USD 3,000 loss on Dec 1, 2023, yielding 15 points. |

Each input PDF is listed in `data/applications.json`. Docker builds two pages per
company from `data/web/publishers.json` and the shared HTML layouts in
`mock_web/templates/`. The New Jersey near-match and regional statistics page
are additional search candidates. Policy labels are kept in this directory.
The twenty cases exercise the fictional rules; accuracy on this set measures only
this synthetic sample. Each live evaluation should record its own trace and
compare the returned score, decision and ticket status with the expected outcome.

The fiscal year for G and S begins after registration. G is one day short of its
second anniversary on the application date. M and U each have an individual loss
exactly on an inclusive band boundary (USD 50,000 and USD 10,000 respectively).
Adding their claims instead would place each company in a higher loss band.
E lacks training and Q lacks incident reporting. In J, the public profile claims
all frames are sourced from suppliers, while the application and company-specific
private evidence confirm manufacturing. The verified exclusion still applies.
A's New Jersey namesake has a different experience band from the New York applicant.

### Checking the source disagreement in J

Run the full workflow with `docker compose run --build --rm underwriting --application cascade-outfitters.pdf`. The report
under `artifacts/recommendation-handoff/` contains the validated application
and website citations from Enrichment. Check the report on the host with
`uv run python evaluation/check_discrepancy.py J <report.json>`.
The evaluator checks the disputed activity, product, direction of the claims,
and source references independently of the recommendation. Its terms are
specific to the English wording of these synthetic source documents.
