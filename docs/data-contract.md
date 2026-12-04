# Commercial Application Data Contract

Status: PDF extraction target schema. The structured-input intake validator is
implemented; the revised PDF contract has standalone validation and a Gemini smoke check.
Application JSON fixtures remain authoring specifications, not runtime PDF intake
inputs. A separate future adapter will handle benchmark JSON.

## Purpose

The assignment uses project-owned mock data and fictional underwriting rules.
Use a business-profile schema compatible with the public Snorkel dataset so a
later benchmark adapter can supply comparable input fields. Compatibility does
not make the two policies or evaluation tasks interchangeable.


## Shared business profile

The source names below follow the public dataset viewer. Verify the physical
schema against a pinned dataset revision before implementing an importer.

| Public source field | Project field | Project representation |
|---|---|---|
| `company name` | `company_name` | Nonblank string |
| `company description` | `company_description` | English business-operations description |
| `annual revenue` | `annual_revenue` | Nonnegative annual USD amount |
| `number of employees` | `number_of_employees` | Nonnegative integer, excluding booleans |
| `total payroll` | `total_payroll` | Nonnegative annual USD amount |
| `number of vehicles` | `number_of_vehicles` | Nonnegative integer, excluding booleans |
| `building construction` | `building_construction` | Source construction description |
| `state` | `state` | US state; preserve original value on import |
| `lob` | `lob` | Requested line of business |
| `task` | `task` | Normalized task identifier with original label retained as metadata |

USD amounts use exact decimal values at validation time; do not round imported
amounts to integers or use binary floats for policy comparisons. Mock amounts may
be whole dollars. Null or absent values mean unknown, not zero. An explicitly
supplied zero vehicle count is valid and differs from missing vehicle information.
Which fields are prerequisites for a decision depends on the task and policy.

Use `general liability` as the initial product and `appetite_check` as the initial
task. Additional LOBs and tasks require their own schemas, rules, and tests. Do not
collapse every benchmark response into approve/deny/escalate: a classification,
deductible, or list of products has a different answer contract.

The later import adapter can map these source task labels:

| Source label | Project task |
|---|---|
| Appetite Check | `appetite_check` |
| Product Recommendations | `product_recommendations` |
| Policy Limits | `policy_limits` |
| Small Business Eligibility Check | `small_business_eligibility_check` |
| Deductibles | `deductibles` |
| Business Classification | `business_classification` |

The public viewer also displays `Small Business Elibility Check`; handle that
observed spelling explicitly in the future importer while preserving the raw
label. Unknown labels must not silently become appetite checks.

## Application-owned context

`company_id` is an opaque code-owned identity, not an LLM-generated or automatically
verified external identifier. Resolve source identity using extracted company
details; a generated ID alone is not proof of a match. Local
enrichment records use the same ID. Keep `case_id`, `run_id`, policy version, and
source provenance in application-owned context. Preserve source row and
company-task identifiers during benchmark ingestion; repeated traces for the same
company-task pair are not automatically independent cases.

Optional `request` text may capture the applicant's question. A benchmark import
must preserve the actual initial request and user-interaction protocol instead
of silently making all user information visible at the start.

## Local mock data

Create applications and enrichment records separately. The current hardcoded
intake fixture in `tests/test_intake.py` is the first mock application and exercises
all shared profile fields. Its values are invented locally and do not come from
a benchmark reference answer.

When enrichment is developed, add matched business records and the history facts
required by our own policy. Declare any extra facts, such as establishment dates
and dated liability losses, as local extensions. Keep benchmark imports free of
invented substitute facts. An unavailable fact must remain unavailable.

Create at least three complete demonstration applications and a separate
failure-injection case. Establish their expected scores and outcomes from the
versioned local policy before implementing those behaviors. Keep expected answers
in test/evaluation fixtures, outside the model input.

## Evaluation boundary

- `reference_answer` and `correct` are evaluator-only fields. The latter describes
  a recorded model's correctness, not whether an applicant should be approved.
- Existing `trace` content includes prior model reasoning and final answers. It
  must not be supplied wholesale as fresh input to either architecture.
- Tool-result extraction from recorded traces would be an offline adaptation;
  it does not reproduce interactive tool selection or information gathering.
- Freeze splits by company/task identity before tuning and account for repeated
  companies across tasks to prevent leakage.
- Verify the matching tools, guidelines, simulator, evaluator, and evaluation set
  before comparing a new score with the paper's reported results. A public trace
  sample alone does not establish that those resources are available.
- Benchmark downloads, runners, and experiment results remain in ignored `bench/`.
  Field compatibility and project documentation remain tracked.

Sources checked on 2026-12-01:

- [Snorkel public dataset and field definitions](https://huggingface.co/datasets/snorkelai/Multi-Turn-Insurance-Underwriting)
- [UNDERWRITE paper](https://arxiv.org/abs/2602.00456)

These sources inform schema compatibility and the later evaluation target. Our
commercial policy and numeric risk score are separate project design decisions.

## Agreed local policy extensions

The local policy uses operating experience (10 points), three-year liability claim
count (25), largest liability loss (20), annual revenue (15), and safety controls (30). Activity exposure is excluded from scoring.
Revenue bands are fixed in `plan.md` under policy `commercial-gl-v1`. Activity-based eligibility exclusions
remain separate from the score.

Local enrichment extensions include:

- `established_date` and authoritative business activity evidence.
- A dated liability ledger with `complete_through`, claim IDs, occurrence dates,
  claim type, `paid_amount`, and `outstanding_reserve` as of the review date.
  Claim types are case- and whitespace-normalized. Only `general liability` losses count.
  The ledger also recognizes `property`, `commercial auto`, and `workers compensation`;
  an unrecognized type requires review.
- Financial records with `annual_revenue`,
  `fiscal_year_start`, and `fiscal_year_end`, for the same completed fiscal year.
- Safety training/procedures, inspections/work records, and incident reporting/
  corrective-action statuses, each explicitly present, absent, or unknown.

Each confirmed absent safety control adds 10 points. Unknown controls require review. Zero revenue also requires review. Detailed boundaries and decision rules live in the plan.

These extensions belong to our mock data. Do not claim that Snorkel supplies
these extra records. Keep unavailable benchmark facts missing
and evaluate benchmark tasks under their own policy rather than forcing the
local score onto them.

The review date is independent of the application. Select the latest unambiguous company snapshot observed on or before that date. Report both dates. A claim ledger that does not cover the review date requires human review.
