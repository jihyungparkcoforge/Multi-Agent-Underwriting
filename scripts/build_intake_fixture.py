"""Rebuild the synthetic PDF fixture with reportlab 4.3.0 (authoring only)."""

from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "data/mock/pdf/office-services.pdf"


def main() -> None:
    styles = getSampleStyleSheet()
    rows = [
        ("Company name", "Example Office Services"),
        ("State", "New York"),
        ("Requested coverage", "general liability"),
        ("Annual revenue", "USD 750,000.00"),
        ("Net income", "USD 90,000.00"),
        ("Fiscal year start", "2025-01-01"),
        ("Fiscal year end", "2025-12-31"),
        ("Employees", "6"),
        ("Annual payroll", "USD 300,000.00"),
        ("Vehicles", "0"),
        ("Building construction", "Non-combustible"),
    ]
    table = Table(rows, colWidths=[180, 300], hAlign="LEFT")
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#edf2f7")),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cbd5e0")),
                ("FONTNAME", (0, 0), (-1, -1), "Helvetica"),
                ("FONTSIZE", (0, 0), (-1, -1), 11),
                ("TOPPADDING", (0, 0), (-1, -1), 9),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 9),
            ]
        )
    )
    document = SimpleDocTemplate(
        str(OUTPUT),
        pagesize=letter,
        invariant=1,
        title="Synthetic Commercial Insurance Application",
    )
    document.build(
        [
            Paragraph("Commercial Insurance Application", styles["Title"]),
            Paragraph("SYNTHETIC TEST DOCUMENT - NOT A REAL APPLICATION", styles["Normal"]),
            Spacer(1, 18),
            Paragraph("Application date: December 1, 2026", styles["Normal"]),
            Spacer(1, 12),
            table,
            Spacer(1, 18),
            Paragraph("Business operations", styles["Heading2"]),
            Paragraph(
                "Remote administrative services only; no manufacturing or construction.",
                styles["Normal"],
            ),
            Spacer(1, 16),
            Paragraph(
                "Financial amounts refer to the completed fiscal year shown above. "
                "All amounts are in USD. Information is declared by the applicant.",
                styles["Normal"],
            ),
            Spacer(1, 20),
            Paragraph("Page 1 of 1", styles["Normal"]),
        ]
    )


if __name__ == "__main__":
    main()
