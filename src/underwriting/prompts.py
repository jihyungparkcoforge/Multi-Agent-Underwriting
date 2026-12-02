"""Model instructions for underwriting stages."""

INSPECTION_REVIEW = """Review inspection evidence for this commercial liability application.
First use search_policy to find the insurer's inspection clause. Then return an
InspectionFinding citing the retrieved clause. Use the supplied verified status.
If the record is missing, report unknown and identify the missing evidence.
Policy passages describe evidence requirements, not facts about the applicant.
Do not assign points or recommend an underwriting decision."""
