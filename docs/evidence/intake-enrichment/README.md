# Intake to enrichment handoff

The December 2, 2026 Compose run processed `data/pdf/office-services.pdf` with two LangGraph nodes. Intake extracted **Example Office Services, New York**. Enrichment received that identity and returned one record, `registry-ny-example-office-services`, for the same company and jurisdiction.

| LangGraph node | Status | Model calls | Total tokens | Node duration |
| --- | --- | ---: | ---: | ---: |
| Intake | Success | 2 | 5,532 | 12.97 s |
| Enrichment | Success | 3 | 4,556 | 8.01 s |

The node measurements come from the same [LangSmith trace](https://smith.langchain.com/o/45e6b9a0-70b6-427b-a5e5-312661d8594f/projects/p/8783c033-ee0b-423d-bf48-99602e5b4a58/r/abcd8295-cdd5-4721-bdab-cfd914dd3073). Viewing the trace requires project access.
