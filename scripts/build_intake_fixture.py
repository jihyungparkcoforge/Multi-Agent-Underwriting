"""Rebuild the synthetic PDF fixture with reportlab 4.3.0 (authoring only)."""

import json
from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

ROOT = Path(__file__).resolve().parents[1]


def build(application: dict) -> None:
    styles = getSampleStyleSheet()
    rows = [
        ("Company name", application["company_name"]),
        ("State", application["state"]),
        ("Requested coverage", application["lob"]),
        ("Annual revenue", f"USD {application['annual_revenue']:,.2f}"),
    ]
    if application["company_id"] == "A":
        # Preserve the original development PDF, including its unused net income field.
        rows.append(("Net income", "USD 90,000.00"))
    rows.extend(
        [
            ("Fiscal year start", "2025-01-01"),
            ("Fiscal year end", "2025-12-31"),
            ("Employees", str(application["number_of_employees"])),
            ("Annual payroll", f"USD {application['total_payroll']:,.2f}"),
            ("Vehicles", str(application["number_of_vehicles"])),
            ("Building construction", application["building_construction"]),
        ]
    )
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
        str(ROOT / "data/pdf" / application["pdf_filename"]),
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
                escape(application["company_description"]),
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
    for application in json.loads((ROOT / "data/applications.json").read_text()):
        build(application)
