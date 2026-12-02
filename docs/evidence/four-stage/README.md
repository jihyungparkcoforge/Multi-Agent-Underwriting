# Full workflow, case A

On December 2, 2026, the default Compose command ran the synthetic office-services PDF through all four nodes. Enrichment matched the New York registry identity to the dated private record `local-mock-A`. The synthetic record supplies the activity code `office_services`, which the fictional policy classifies as permitted. Risk scoring returned 0. Recommendation received score 0, permitted activity, source `local-mock-A`, and an empty issue list. The validated decision was **approve** with no review ticket.

| Stage | Model calls | Tokens | Node duration |
|---|---:|---:|---:|
| Intake | 2 | 5,486 | 11.80 s |
| Enrichment | 3 | 4,580 | 8.41 s |
| Risk scoring | 1 | 2,257 | 4.30 s |
| Recommendation | 1 | 546 | 1.41 s |

The root run recorded 12,869 tokens and 26.14 seconds of elapsed time. The measurements apply to this application and run. [LangSmith trace with the four stage inputs and outputs](https://smith.langchain.com/o/45e6b9a0-70b6-427b-a5e5-312661d8594f/projects/p/8783c033-ee0b-423d-bf48-99602e5b4a58/r/c24c8b52-93cd-4235-a87e-1e5a5f248590).
