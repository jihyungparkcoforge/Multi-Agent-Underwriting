# Standalone recommendation check

On December 2, 2026, the configured Foundry model proposed `approve` for synthetic case A. The policy check accepted the proposal and the stage returned `ticket_id: null`.

| Input | Value |
|---|---|
| Score from the [three-stage run](../enrichment-scoring/README.md) | 0 |
| Activity classification supplied for this standalone check | permitted |
| Activity evidence reference | local-mock-A |
| Unresolved issues supplied | none |

The model cited the permitted activity, absence of unresolved issues, and score below the policy threshold of 30. The standalone LangSmith run ID is `01a238b7-2da3-7349-aa86-9aa8a727b4d3`. The activity classification was supplied directly for this check. Deriving it from the matched evidence belongs to the four-stage workflow.
