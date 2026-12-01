# Multi-Agent Underwriting Pipeline — Project Design and Development Plan

Date: 2026-12-01

Status: Pre-implementation design baseline. Functional policies and development defaults are specified below. Deployment access and pricing must be verified before live runs. Development will follow test-driven development (TDD).

## 1. Purpose and Scope

Evaluate new personal auto insurance applications through intake → enrichment → risk scoring → recommendation. Each agent uses an LLM for its reasoning step. The final outcome is `approve`, `deny`, or `escalate`. Here, `escalate` means referring the application to a human underwriter for review.

- Limit each application to one driver, one vehicle, and one fictional insurance product.
- Accept required structured fields plus free-text descriptions of vehicle use, accidents, and other relevant circumstances.
- Retrieve vehicle information and driving/accident history from fixed local mock datasets.
- Use fictional underwriting rules and synthetic data to validate behavior; this project does not reproduce a real insurer's underwriting policy.
- Exclude premium calculation, post-accident coverage decisions, and claims settlement.
- Exclude applicant follow-up and pause/resume workflows. Confirmed missing required information leads to denial after checking available sources; technical failures lead to escalation.

LLMs interpret narrative input, compare records, identify risk factors, and explain recommendations. Model-generated outputs remain small and task-specific. Application code owns record retrieval, identifiers, score calculation, state management, tracing, and validation.

## 2. State and Memory Decision

**Use shared state scoped to each case.**

The default flow is sequential, but an agent can request additional work from an earlier stage when evidence is insufficient. Shared state keeps current evidence, result validity, and iteration counters in one case record. Message passing would be simpler for a strictly forward-only pipeline; this design also needs to invalidate and recompute downstream results after evidence changes.

- Start with an in-memory state object per case. Recovery after a process restart is outside the current scope.
- Do not share mutable case data across applications through a global state object.
- Agent functions receive explicit inputs and return structured results. The orchestrator owns state updates and transitions.
- Preserve the original application and retrieved source records. Keep model interpretations separate so they cannot overwrite source facts.
- Associate each stage result with its evidence and input version. Invalidate downstream results when an upstream result changes.
- Retain invalidated results in the audit history, but do not use them to support the final recommendation.

Main fields in the case record:

| Field | Purpose |
|---|---|
| `case_id`, `run_id` | Identify the application and execution |
| `raw_application` | Preserve the original application unchanged |
| `intake_result` | Normalized application data, missing fields, and inconsistencies |
| `enrichment_result` | Retrieved facts, source IDs, and discrepancies between records |
| `risk_result` | Validated risk factors with a score calculated by code |
| `recommendation_result` | Recommendation, reasons, and supporting evidence |
| `state_version`, per-stage input versions | Prevent reuse of stale conclusions |
| `current_stage`, `case_status` | Track progress, completion, and required human review |
| `rework_count`, per-call retry counters | Limit evidence rework separately from failure retries |
| `events` | Trace every attempt and transition |

This case record is maintained by application code. Agents receive only the relevant fields for their stage and never generate or rewrite the entire record. Identifiers, timestamps, versions, counters, and trace events are not part of the LLM output contract.

## 3. Agent Inputs and Outputs

| Agent | Inputs | LLM reasoning | Small model-generated output |
|---|---|---|---|
| `intake_agent` | Structured application fields and a short applicant statement | Interpret vehicle use and identify missing or contradictory information | `vehicle_use`, `issues`, `reason` |
| `enrichment_agent` | Intake result and mock records retrieved by code | Compare application statements with retrieved records | `issues`, `reason` |
| `risk_scoring_agent` | Current application facts, enrichment findings, and a short risk-factor table | Identify supported risk factors and explain their relevance | `factor_codes`, `reason` |
| `recommendation_agent` | Validated risk factors, calculated score, unresolved issues, and underwriting policy | Recommend approval, denial, or human review and explain why | `decision`, `reason` |

The output contracts follow these constraints:

- Use flat objects, short explanations, and small lists of predefined codes. Avoid nested evidence graphs or duplicated source records.
- Use `vehicle_use` values `personal`, `commute`, `commercial`, or `unknown`. Delivery and rideshare use count as commercial, including occasional use.
- Use issue codes `missing_vehicle_use`, `conflicting_vehicle_use`, `accident_history_mismatch`, and `violation_history_mismatch`. Other required-field problems are detected by code.
- Validate structured application fields in code. The model does not need to regenerate driver IDs, vehicle IDs, or fields already supplied in structured form.
- Retrieve mock records and attach their source identifiers in code. Enrichment interprets those records rather than generating replacement facts.
- Calculate factor points and the total risk score in code. The risk agent identifies factors; it does not generate arithmetic or a separate scoring formula.
- Include `needs_rework` as a boolean, defaulting to false, for enrichment, risk scoring, and recommendation. Reuse `reason` to explain the request; code determines the permitted destination from the current stage.
- Limit `reason` to 300 characters, `issues` to four distinct allowed codes, and `factor_codes` to four distinct allowed codes. Each model output has at most four top-level fields.
- For a rework response, recommendation may return `decision: null` and risk scoring may return an empty factor list. These are control responses, not accepted decisions or completed assessments.
- Keep incomplete outputs out of accepted stage results. Unknown information must remain explicit rather than being filled with guessed values.

Every agent must be callable and testable independently of the orchestrator. The agent function combines the validated model output with application-owned data to produce its stage result. Encode these contracts as schemas and failing tests before implementing the corresponding behavior.

Code checks selected risk factors against the policy table and underlying facts, including unsupported, duplicated, or omitted required factors, before calculating a score. The recommendation must also pass policy validation before acceptance. Record validation failures in the trace rather than silently converting them into successful results.

## 4. Normal Flow and Rework Requests

Default sequence:

```text
Intake → Enrichment → Risk scoring → Recommendation → Policy validation → Result
```

Agents propose why rework is needed. They do not directly invoke another agent or change the execution position. The orchestrator executes only permitted transitions.

| Backward transition | Permitted purpose |
|---|---|
| Enrichment → Intake | Recheck extraction omissions or interpretations against the original application |
| Risk scoring → Enrichment | Retrieve or compare additional mock records needed for assessment |
| Recommendation → Risk scoring | Reassess overlooked evidence or incorrectly applied risk factors |

A model requests rework with `needs_rework: true` and a short `reason`. The orchestrator maps the current stage to the permitted earlier stage in the table, checks that the request is actionable, and records the destination itself. Arbitrary routing and model-generated evidence identifiers are unnecessary.

- Allow at most two backward transitions per case. Count each transition separately when moving back through multiple stages.
- When rework cannot make progress, classify the cause: confirmed missing required information leads to `deny`; unresolved model interpretation or exhausted rework leads to `escalate`.
- Check the raw application and relevant available mock sources before declaring information missing. Do not require an extra LLM call when code can establish absence.
- Do not invent facts or ask the applicant for additional input. A timeout or failed lookup is not proof that a fact is missing.
- Record an application/lookup discrepancy, use the designated authoritative record for scoring, and include the discrepancy in the final explanation. A discrepancy alone does not force escalation.
- Rerun affected downstream stages when rework changes the result.
- Do not automatically restart a case after a final outcome or referral has been recorded.

## 5. Application Data and Fictional Underwriting Policy

These rules are educational assumptions for a fictional product, not real insurance eligibility rules. No age, credit, medical, or demographic factors are used. Driving experience is measured from the license start date, not the applicant's age.

### 5.1 Application and mock data

| Source | Fields | Ownership and validation |
|---|---|---|
| Application | `applicant_id`, `vehicle_id`, `annual_mileage`, `statement`; optional `declared_accidents`, `declared_violations` | IDs are nonempty strings. Mileage is a positive integer in miles/year. Optional declarations describe the same three-year history window and are nonnegative integers. Code rejects invalid types rather than coercing them silently. |
| Driver record | `applicant_id`, `license_start_date` | Local mock source; code derives completed years of driving experience. |
| Vehicle record | `vehicle_id`, `applicant_id`; optional `verified_use` | Local mock source verifies vehicle ownership. When provided, verified use takes precedence over the interpreted applicant statement. |
| History record | `applicant_id`, `complete_through`, `accidents`, `violations` | Accident entries contain `event_id`, `date`, `at_fault`; violation entries contain `event_id`, `date`, `moving`. Code counts only at-fault accidents and moving violations. |
| Execution context | `application_date`, `case_id`, `run_id`, policy version | Generated or supplied by application code, never by the LLM. Use a fixed date in tests and demonstrations. |

Use 2026-12-01 as the initial demonstration date. Count events from the date three calendar years earlier through the application date, inclusive. For a leap-day boundary, use February 28 when the target year is not a leap year. Reject future-dated or duplicate events and invalid record structures as data errors requiring escalation. History must be complete through the application date; a successful, complete empty history means zero events, while an absent history record means missing information.

Required decision facts are valid applicant/vehicle identity, matched vehicle ownership, annual mileage, driving experience, a complete history record, and a known vehicle-use category. The statement supports use classification; an authoritative vehicle-use record can resolve an absent or ambiguous statement. Optional accident/violation declarations are not prerequisites for a decision.

Local history overrides applicant declarations. Vehicle-use records, when present, override narrative interpretation. Preserve both values and explain discrepancies without applying an additional mismatch penalty. Never use a record belonging to another applicant or vehicle. A mismatched returned record is a data-integrity error, not evidence that the applicant is ineligible.

### 5.2 Risk factors and points

Calculate points from validated facts. The LLM selects applicable factor codes and explains them; code verifies that the selection matches the policy, then calculates the score. A zero-point category requires no factor code.

| Factor | Condition | Code | Points |
|---|---|---|---:|
| Driving experience | Less than 2 completed years | `experience_under_2` | 20 |
| Driving experience | At least 2 but less than 5 completed years | `experience_2_to_4` | 10 |
| Driving experience | At least 5 completed years | — | 0 |
| At-fault accidents in the last 3 years | Exactly 1 | `one_accident` | 20 |
| At-fault accidents in the last 3 years | 2 or more | `multiple_accidents` | 40 |
| Moving violations in the last 3 years | Exactly 1 | `one_violation` | 10 |
| Moving violations in the last 3 years | 2 or more | `multiple_violations` | 20 |
| Annual mileage | Up to and including 10,000 | — | 0 |
| Annual mileage | Greater than 10,000 and at most 20,000 | `mileage_10k_to_20k` | 10 |
| Annual mileage | Greater than 20,000 | `mileage_over_20k` | 20 |

Zero accidents or violations contribute zero points. Use at most one code per factor category. The score is the sum of the four categories, ranging from 0 to 100. Commercial use is a separate exclusion and adds no points.

### 5.3 Decision precedence

Apply the following rules to verified facts:

1. **Confirmed commercial use:** `deny` immediately, even when unrelated facts are missing. This includes delivery and rideshare use. Skip unnecessary downstream stages and record why they were skipped.
2. **Confirmed missing or invalid required application information:** `deny` after checking the available original application and relevant mock sources. State what prevented assessment. Do not fabricate a risk score or present this as a high-risk finding.
3. **Technical or source-integrity failure:** use the bounded recovery policy, then `escalate` if unresolved. Do not convert an unavailable service, malformed model response, or untrusted record into missing-information denial. If a commercial-use exclusion was already validly established, no further calls are needed.
4. **Complete, validated facts:** apply the score bands below. If interpretation cannot be resolved within the rework/correction limits, `escalate` instead of accepting an unverified score.

| Validated score | Outcome |
|---|---|
| 0–29 | `approve` |
| 30–59 | `escalate` |
| 60–100 | `deny` |

Code owns all finalization checks. Reject unsupported, duplicated, or omitted required factors and recommendations that contradict the policy. Agreement between agents does not bypass these checks. Application data, state version, and supporting evidence must match the current case. A model explanation cannot override the validated outcome.

Early denials and operational escalations are application-controlled terminal paths. They may skip remaining agents; record skipped stages rather than inventing outputs or token usage. The three primary demonstrations use complete personal-use applications so all four agents execute.

## 6. Failure Handling

**Keep evidence rework separate from failure retries.** Rework adds or reexamines decision evidence; a retry repeats a failed call.

- Classify retryable failures, such as transient timeouts, and bound the number of retries.
- Do not store malformed responses or failed policy validations as successful results. Allow one correction call with concise validation feedback; a second invalid response leads to `escalate`.
- On retry exhaustion, record a `escalate` outcome with the failed stage and reason.
- Do not continue recommendation using a failed risk result.
- Allow at most three provider calls per stage visit, including transport retries and any correction call. A correction does not reset this budget.
- Use a 30-second timeout per provider call and retry transient timeouts/connection failures after 1 second, then 2 seconds. Do not retry authentication or configuration errors.
- Disable SDK automatic retries so the orchestrator owns the attempt count and tracing.
- Enforce a 120-second overall case deadline, including calls, rework, and delays. On expiry, cancel outstanding work and record `escalate`; no result may be accepted afterward. Use injected clocks/sleep functions for deterministic tests.

After validating the normal four-stage flow, inject persistent timeouts into the risk call for a specific mock case. Capture output showing retries followed by human referral without a process crash. Clearly distinguish this injected-failure run from live LLM runs.

## 7. Tracing, Cost, and Latency

Implement and verify tracing as soon as the first two agents are connected. Record the following for each call attempt:

- `case_id`, `run_id`, stage/attempt IDs, and agent name.
- Actual input and output, referenced records, and state versions.
- Start/end timestamps and duration measured with a monotonic clock.
- Model identifier and provider-reported input/output token usage, with cache-related usage separated when applicable.
- Success, failure, or validation rejection; error type; and reasons for retries or backward transitions.

Include initial calls, rework, and retries in each case's cost. Record the applicable token prices and calculate cost from actual usage. If usage for a failed call is unavailable, mark it unknown rather than assuming zero.

Measure total case latency directly from initial start to final outcome, including retry delays, lookups, and validation. Distinguish the sum of stage durations from total elapsed time.

Use a real-time target of at most 15 seconds and a cost target of at most USD 0.02 per completed case. These are project evaluation targets, not measured results. For overnight batch analysis, assume 100 cases within an 8-hour window using one sequential worker. Report deadline exits and human-review referrals separately from automated decisions.

Use the three cases' actual costs and latencies to assess these targets. Estimate sequential batch runtime and cost with explicit assumptions; do not claim that three runs establish production p95 latency, throughput guarantees, or a completed 100-case batch.

## 8. Test-Driven Development and Demonstrations

Use the **red → green → refactor** cycle for each behavior:

1. Define the expected behavior and write a focused test before implementing it.
2. Run the test and confirm that it fails because the behavior is absent or incorrect. Resolve environment or test-collection failures separately.
3. Implement the smallest change that satisfies the test.
4. Run the relevant tests, then refactor while preserving their passing behavior.
5. Record the test and implementation evidence before integrating the next stage.

Apply this cycle to agent functions, output validation, handoffs, tracing, rework, and failure handling. Introduce tests and implementations incrementally instead of scaffolding a complete four-agent pipeline at the outset.

Tests should focus on one behavior, use parametrization for repeated inputs, and explain mock boundaries with short English comments. Related assertions may remain together when they establish one contract. Resolve type warnings rather than suppressing them, and prioritize meaningful failure cases over coverage alone.

- Pass standalone unit tests with known inputs before connecting each agent.
- Control LLM responses with fakes/mocks in unit tests. Distinguish real adapter/validation behavior from substituted external calls.
- Also record standalone checks using the live LLM before connection. These are separate evidence from unit-test results.
- Write tests for case isolation, handoff inputs, backward-transition limits, downstream invalidation, unsupported or missing risk factors, score boundaries, and contradictory recommendations before implementing those behaviors.
- Verify recovery after a timeout and referral after retry exhaustion. Include the exhaustion path in the required failure demonstration.
- When CLI, configuration, or connection code is added, test its relevant normal, error, and cleanup behavior.

Full-pipeline demonstrations:

| Case | Mock facts at the demonstration date | Expected outcome |
|---|---|---|
| A | Personal use, 8 years of experience, no accidents/violations, 8,000 miles/year | Score 0 → `approve` |
| B | Personal use, 1 year of experience, 2 at-fault accidents, 1 moving violation, 12,000 miles/year | Score 80 → `deny` |
| C | Personal use, 3 years of experience, 1 at-fault accident, no violations, 8,000 miles/year | Score 30 → `escalate` |
| F | Complete application; the risk call persistently times out | Retry → `escalate`, without crashing |

A–C each execute all four agents and have complete matching records. F is a separate injected-failure run, not a replacement for a primary demonstration. Include additional tests for commercial-use denial, confirmed missing-information denial, authoritative history overriding a declaration, and successful rework with downstream invalidation.

Boundary tests cover exact driving anniversaries, the inclusive three-year history window, 10,000/20,000-mile thresholds, factor caps, and score-band boundaries. Test the decision function at 29/30 and 59/60 even though the initial factor table generates scores in multiples of ten. Keep live-model checks separate from controlled unit-test results.

## 9. Implementation Sequence and Evidence

Capture test failures, passing results, and integration runs at the stage when they occur. Each stage below follows the TDD cycle described in Section 8. Live model checks supplement deterministic tests and are recorded separately.

1. Review and commit this design with basic project configuration **before implementation**. Verify deployment prerequisites before live checks.
2. Write and run intake tests first, implement intake, refactor, and record a standalone live-call check.
3. Write and run enrichment tests first, implement enrichment independently, refactor, and record its standalone live-call check.
4. Write a failing two-stage handoff test, then **connect only Intake → Enrichment** and verify the actual handoff.
5. Write trace-content tests, then **add tracing while only these two stages are connected**. Capture input, output, duration, and usage.
6. Write risk-factor and score-calculation tests, implement risk scoring independently, and check its live output. Then write the handoff test, connect the stage, and verify the three-stage trace.
7. Write recommendation and policy-consistency tests, implement recommendation independently, and check its live output. Then write the handoff test, connect the stage, and verify the normal four-stage trace.
8. Write failing tests for bounded rework, invalidation, and termination; implement those transitions and verify their behavior.
9. After the normal flow works, write tests using injected failures; implement retry and referral handling, then capture retries followed by `escalate` without a crash.
10. Capture complete traces for three mock applications and analyze cost and latency.
11. Push the final code, tests, and tracing through CI and verify a passing run.

Associate commits with the commands and original logs captured at each stage, including the red/green results. CI configuration may be introduced early. Stage-specific commits provide a traceable development history; they are a project practice rather than an additional assignment deliverable.

## 10. Final PDF Structure and Rubric

| Order | Evidence to include | Associated points |
|---|---|---:|
| 1 | State/memory decision and rationale documented before implementation | 8 |
| 2 | Standalone tests for all four agents and passing terminal output | 15 |
| 3 | Full pipeline code and state-sharing mechanism | 15 |
| 4 | Tracing implementation | 15 |
| 5 | Legible complete traces for three applications | 8 |
| 6 | Actual cost/latency calculations and real-time versus batch analysis | 12 |
| 7 | Failure injection, handling code, and retry → referral output | 17 |
| 8 | Passing CI run | 10 |

Place staged development evidence in the corresponding sections. Record commit identifiers for final demonstrations and CI, and expand test logs so the executed scope is visible. Distinguish minimum assignment requirements from additional validation evidence.

## 11. Implementation Defaults and Release Gates

| Setting | Baseline |
|---|---|
| Language and environment | Python 3.11, `uv`, committed lockfile |
| Test and code checks | pytest, Ruff, Pyright; deterministic unit tests in CI |
| Model integration | Anthropic through Azure AI Foundry; one deployment shared by all four agents |
| Deployment selection | Required `FOUNDRY_MODEL` setting; record the underlying model/version in run metadata |
| Model output | Structured output with the small contracts in Section 3; output token limit 512 per call |
| Data and execution | Local synthetic JSON datasets; sequential CLI execution; no additional API server |
| Trace storage | JSONL events plus a readable per-case terminal summary |
| Backward transitions | At most 2 per case |
| Provider calls | At most 3 per stage visit; one validation correction within that limit |
| Time limits | 30 seconds per call; 120 seconds per case |
| Evaluation targets | 15 seconds and USD 0.02 per case; 100-case overnight batch estimate within 8 hours |
| Development process | TDD with separate test and implementation commits; passing PR checks before merge |

Keep provider configuration and credentials outside source control. Before the first live check, verify the configured deployment, structured-output support, and token accounting. Record the actual model identity and current applicable pricing source/date; do not infer a price from a deployment alias. Use the same model configuration for all three primary demonstrations, and document any later change.

Initial setup files include `.gitignore`, `pyproject.toml`, the dependency lockfile, `.env.example` without secrets, and CI configuration. Setup must not pre-implement or connect all four agents. An empty test suite is not evidence of passing agent tests; document any temporary bootstrap CI behavior explicitly.

For each development stage, commit the test first, record its expected failure, then commit the implementation and passing results. Open a PR for the completed stage and merge only after required checks pass. Preserve test/implementation commits using a merge commit rather than squash merging. Record contemporaneous commands and logs alongside commit identifiers.

The design baseline precedes implementation. Results and performance measurements will be added only after the corresponding executions have been performed.
