# Part 5 · Scoring timeout

Case F reuses the synthetic office-services PDF and the evidence from case A.
Intake and enrichment ran against their configured live providers. Every scoring
attempt used an injected model that raised the Foundry SDK timeout exception.
The workflow kept the intake and enrichment results between attempts.

The [terminal transcript](terminal.txt) shows the one- and two-second retry
delays and the final referral. The root run completed successfully with three
failed scoring calls, no accepted risk score, and an escalation. SQLite contained
one open ticket (ID 2) for this run. The workflow created the technical referral
directly, so a second model was not required to approve human review.
[LangSmith trace](https://smith.langchain.com/o/45e6b9a0-70b6-427b-a5e5-312661d8594f/projects/p/8783c033-ee0b-423d-bf48-99602e5b4a58/r/8eee64a0-0d1a-4bcd-a91e-0f02751da510)

Run from the project root with the normal Compose credentials configured:

```bash
docker compose run --build --rm underwriting /app/.venv/bin/python scripts/check_scoring_workflow.py --simulate-scoring-timeout
```

A separate deterministic test exercises recovery after the first scoring timeout.
A successful second call allows the workflow to finish case A with approval.
