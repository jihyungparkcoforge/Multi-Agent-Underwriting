# PDF intake development fixture

`office-services.json` is a manually specified evaluator answer for the one-page
synthetic application in `data/mock/pdf/office-services.pdf`. The PDF was rendered
and visually inspected; each evidence quote was checked against extracted text.
This is a development fixture, not a held-out evaluation or live extraction result.

The expected response includes all 13 fields, page references, and short quotes.
Unit tests return it from a fake external model to exercise response validation.
The application must never send this answer or the original authoring JSON to a
live model. Live extraction accuracy requires a separate run against the PDF.

The PDF generator is `scripts/build_intake_fixture.py`, using reportlab 4.3.0 as an
authoring-only dependency. Tests consume the committed PDF and do not regenerate
it or require reportlab. The generator contains no expected risk decision.

PDF SHA-256: `97fcd90e417e7db45d7cbd3b00e3d21cc97401188320722beb7d6e9df5617b2f`.

Negative-income and conflict unit tests use alternative scripted responses. They
verify contracts, not grounding in this particular PDF. Separate matching PDF
variants are required before claiming live missing/conflicting-field accuracy.
