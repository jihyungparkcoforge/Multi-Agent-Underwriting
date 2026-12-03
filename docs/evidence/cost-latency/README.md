# Model cost and end-to-end latency

The three completed applications averaged **$0.10076 in model usage and 29.27 seconds per case**. Costs use actual model-call token counts from the December 2, 2026 traces and standard USD API rates. Each recalculated amount matched its LangSmith root run to six decimal places. Provider invoices, negotiated discounts, taxes, hosting, and tracing charges are outside this calculation.

| Completed case | Gemini input / output tokens | Foundry input / output tokens | Model cost (USD) | Elapsed |
|---|---:|---:|---:|---:|
| [A · approve](https://smith.langchain.com/o/45e6b9a0-70b6-427b-a5e5-312661d8594f/projects/p/8783c033-ee0b-423d-bf48-99602e5b4a58/r/c24c8b52-93cd-4235-a87e-1e5a5f248590) | 4,410 / 1,076 | 6,202 / 1,181 | $0.077798 | 26.14 s |
| [B · escalate](https://smith.langchain.com/o/45e6b9a0-70b6-427b-a5e5-312661d8594f/projects/p/8783c033-ee0b-423d-bf48-99602e5b4a58/r/82c85f70-bfad-439b-a414-41710c611366) | 4,399 / 1,077 | 16,506 / 1,673 | $0.128836 | 31.43 s |
| [C · deny](https://smith.langchain.com/o/45e6b9a0-70b6-427b-a5e5-312661d8594f/projects/p/8783c033-ee0b-423d-bf48-99602e5b4a58/r/a3d73994-9161-47f3-a0b8-f9461fb0b721) | 4,464 / 1,156 | 9,565 / 1,332 | $0.095632 | 30.23 s |

### Calculation

The responses identify Gemini 4 Neon and Claude Opus 5.5. Per million tokens, Gemini standard pricing was $3 input and $15 output, including thinking tokens. Microsoft Foundry listed $4 input and $20 output for Claude Opus 5.5. The calls recorded zero cache-read and cache-write tokens. Reasoning tokens are already included in output. [Google Gemini API pricing](https://ai.google.dev/gemini-api/docs/pricing#gemini-4-neon) · [Microsoft Foundry pricing for Claude Opus 5.5](https://techcommunity.microsoft.com/blog/azure-ai-foundry-blog/claude-opus-5-5-comes-to-microsoft-foundry-for-long-running-coding-and-knowledge/4558051)

For case A, `(4410 × 3 + 1076 × 15 + 6202 × 4 + 1181 × 20) / 1,000,000 = $0.077798`. The same calculation gives **$0.302266** across the three successful runs. Token counts are summed once over model calls. Elapsed time is the root workflow's end timestamp minus its start timestamp, including searches, validation, and orchestration.

B also incurred **$0.120653** over **26.74 seconds** in a separate failed development attempt. Its usage was 4,235 input and 908 output tokens for Gemini, and 16,097 input and 1,497 output tokens for Foundry. Including both attempts, B consumed **$0.249489**, and the four measured runs consumed **$0.422919**. The successful B trace followed a code correction and a manual rerun. [Failed B trace](https://smith.langchain.com/o/45e6b9a0-70b6-427b-a5e5-312661d8594f/projects/p/8783c033-ee0b-423d-bf48-99602e5b4a58/r/3281a232-fffe-4513-a8e1-11f694914ba2)

### Real-time and overnight suitability

For an interactive service promising a decision within **10 seconds**, all three cases missed the target. A user-facing service could acknowledge receipt immediately and return the decision asynchronously. B had the highest cost and Foundry input usage. A ran with a smaller search corpus, so the observed spread includes differences in the available evidence.

For an **eight-hour overnight window and 100 comparable applications**, serial execution at the observed mean projects to **49 minutes and $10.08** in model usage at the same standard rates. This workload fits the example window with room for retries. These are illustrative service targets and a projection from three successful runs. A production capacity estimate would also need queueing time, failure frequency, and tail latency under representative load.
