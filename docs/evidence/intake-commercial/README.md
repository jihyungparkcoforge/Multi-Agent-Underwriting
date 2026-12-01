# Commercial Intake: Red and Green Stages

The scope changed to commercial insurance before any intake behavior was
implemented. The earlier personal-auto run remains unchanged in
[the original evidence directory](../intake/README.md) and commit `0e2aa0a`.

The current tests use a project-owned fictional company with the shared business
profile fields in [the data contract](../../data-contract.md). They specify a
business summary, allowed intake issue codes, explanation limits, required output
fields, rejection of malformed responses, and preservation of the application.
The fake replaces only the external model response; no live calls were made.

The [captured terminal output](red-pytest.txt) records 33 collected tests and 33
failures, all reaching the explicit `NotImplementedError` in `intake_agent`.
Pytest exited with code 1. There were no collection/import failures. Ruff lint
and format checks passed; Pyright reported zero errors and warnings; the existing
uv lockfile remained valid.

This is a red-stage contract revision, not a completed agent, passing pipeline,
or benchmark result. Implement parsing and validation in a subsequent green-stage
increment. Provider integration, structured input validation, grounded summary
checks, and a standalone live-model demonstration require further evidence before
integration with enrichment.

## Green-stage implementation

After the red-stage contract commit `2293ac9`, intake now calls the injected model
once with a copy of the application and validates its JSON response. It rejects
missing or unexpected fields, invalid text lengths, and unsupported or duplicate
issue codes, then returns an immutable `IntakeResult`. Provider errors propagate
to the caller; retry and escalation belong to the later failure-handling stage.

The [green terminal output](green-pytest.txt) records all 33 existing tests passing
without changing the test contract. Ruff lint and formatting checks passed, and
Pyright reported zero errors and warnings. The red log above remains unchanged.

These results verify parsing and validation with scripted model responses. They
do not demonstrate live reasoning, provider integration, or a connected pipeline.
A standalone live-model check is still required before connecting enrichment.
