"""Build both public HTTP origins from publishable case data and shared layouts."""

import json
from html import escape
from pathlib import Path
from string import Template


def render(root: Path) -> None:
    layouts = Path(__file__).with_name("templates")
    publications = json.loads((root / "publishers.json").read_text())
    for origin, key, default, alternate in (
        ("public", "registry_id", "registry.html", "registry-filing.html"),
        ("company", "website_id", "company.html", "company-faq.html"),
    ):
        templates = {
            "standard": Template((layouts / default).read_text()),
            "alternate": Template((layouts / alternate).read_text()),
        }
        (root / origin).mkdir(exist_ok=True)
        for company in publications:
            template = templates[company.get("layout", "standard")]
            page = template.substitute({field: escape(value) for field, value in company.items()})
            (root / origin / f"{company[key]}.html").write_text(page)


if __name__ == "__main__":
    render(Path("/publications"))
