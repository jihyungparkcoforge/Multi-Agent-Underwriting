# Enrichment to scoring handoff

On December 2, 2026, a standalone Foundry call scored synthetic case A at **0** with no positive-point factors. The subsequent Compose run started from `data/pdf/office-services.pdf`. Intake extracted Example Office Services, New York. Enrichment matched `registry-ny-example-office-services` and selected the private record `local-mock-A` for the application date. The scoring span received company `A`, date `2026-12-01`, and that source ID. Its verified output was **0** under `commercial-gl-v1`.

The private fixture documents establishment on December 1, 2018, a complete empty claim ledger through the application date, USD 750,000 annual revenue, and three present safety controls. A missing ledger fails evidence validation before a score can be accepted.

| Stage | Model calls | Tokens | Node duration |
|---|---:|---:|---:|
| Intake | 2 | 5,644 | 10.37 s |
| Enrichment | 3 | 4,635 | 30.37 s |
| Risk scoring | 1 | 2,241 | 4.15 s |

All measurements and the scoring input and output belong to the [same LangSmith trace](https://smith.langchain.com/o/45e6b9a0-70b6-427b-a5e5-312661d8594f/projects/p/8783c033-ee0b-423d-bf48-99602e5b4a58/r/71d69c9b-0941-4f73-a8d9-0bee6ebe2da5). Project access is required.
