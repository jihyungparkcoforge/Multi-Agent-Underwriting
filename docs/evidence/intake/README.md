# Intake: Initial Red Stage

Status: Superseded personal-auto scope. Commit `0e2aa0a` records the original
33-test run. Its terminal log is preserved unchanged and is not evidence for the
current commercial intake contract. See [the commercial intake record](../intake-commercial/README.md).

This evidence was captured before implementing intake behavior or connecting any
agents. The test commit contains only the intake interface, output types, an
unimplemented function, standalone tests, and supporting documentation.

## Scope

The tests specify model invocation, preservation of the application, accepted
vehicle-use categories and issue codes, explanation length, required fields, and
rejection of malformed or unexpected model output. Each parametrized case has a
separate reported outcome. The typed fake replaces the model call, while the
future intake implementation will perform the actual parsing and validation.

These tests do not establish live classification quality. Provider integration,
prompt behavior, structured application validation, and a standalone live check
will need their own incremental tests and evidence before connecting intake to
enrichment. No retries or orchestration have been introduced.

## Observed result

- Collection: 33 tests collected successfully.
- Execution: 33 failed, with pytest exit code 1.
- Cause: every test reaches the intake function's explicit
  `NotImplementedError("Intake agent is not implemented")`.
- No missing imports or test-collection errors caused the red result.
- Ruff lint and format checks passed. Pyright reported zero errors and warnings.

The [original terminal output](red-pytest.txt) contains the command, case names,
failure locations, summary, and exit code. The commit containing this evidence
also contains the exact tested source and test files; identify it through
`git log -- docs/evidence/intake/red-pytest.txt`.

This was intentionally not a passing CI milestone. The scope changed before
implementation; subsequent work follows the commercial contract and its new red
record rather than implementing the superseded vehicle-use behavior.
