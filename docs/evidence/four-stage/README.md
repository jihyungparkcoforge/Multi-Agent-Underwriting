# Full workflow, case A

On December 2, 2026, the default Compose command ran the synthetic office-services PDF through all four nodes. Enrichment matched the New York registry identity to the dated private record `local-mock-A`. The synthetic record supplies the activity code `office_services`, which the fictional policy classifies as permitted. Risk scoring returned 0. Recommendation received score 0, permitted activity, source `local-mock-A`, and an empty issue list. The validated decision was **approve** with no review ticket.

| Stage | Model calls | Tokens | Node duration |
|---|---:|---:|---:|
| Intake | 2 | 5,486 | 11.80 s |
| Enrichment | 3 | 4,580 | 8.41 s |
| Risk scoring | 1 | 2,257 | 4.30 s |
| Recommendation | 1 | 546 | 1.41 s |

The root run recorded 12,869 tokens and 26.14 seconds of elapsed time. The measurements apply to this application and run. [LangSmith trace with the four stage inputs and outputs](https://smith.langchain.com/o/45e6b9a0-70b6-427b-a5e5-312661d8594f/projects/p/8783c033-ee0b-423d-bf48-99602e5b4a58/r/c24c8b52-93cd-4235-a87e-1e5a5f248590).

## Repair and roofing applications

On December 2, 2026, two additional runs used separate PDFs and the ten-company web corpus. All four nodes succeeded in each linked trace. The SQLite ticket table was checked by run ID.

| Case | Verified source | Score | Decision | SQLite ticket | Tokens | Elapsed |
|---|---|---:|---|---|---:|---:|
| [B · Example Repair Shop](https://smith.langchain.com/o/45e6b9a0-70b6-427b-a5e5-312661d8594f/projects/p/8783c033-ee0b-423d-bf48-99602e5b4a58/r/82c85f70-bfad-439b-a414-41710c611366) | local-mock-B | 42 | escalate | 1, open | 23,655 | 31.43 s |
| [C · Example Roofing](https://smith.langchain.com/o/45e6b9a0-70b6-427b-a5e5-312661d8594f/projects/p/8783c033-ee0b-423d-bf48-99602e5b4a58/r/a3d73994-9161-47f3-a0b8-f9461fb0b721) | local-mock-C | 0 | deny | none | 16,517 | 30.23 s |

B exceeded the referral threshold of 30. C had no positive scoring factors, but its verified roofing activity is excluded by the policy. The table reports usage for the successful runs only. A's earlier run used the smaller search corpus.

B's [first attempt](https://smith.langchain.com/o/45e6b9a0-70b6-427b-a5e5-312661d8594f/projects/p/8783c033-ee0b-423d-bf48-99602e5b4a58/r/3281a232-fffe-4513-a8e1-11f694914ba2) stopped at risk validation because the model copied versioned clause IDs into the factor-code field. The policy input now labels each rule with its actual factor identifier. Python still rejects conflicting selections and attaches versioned citations to the accepted result. The successful B run was a new execution after this correction.
