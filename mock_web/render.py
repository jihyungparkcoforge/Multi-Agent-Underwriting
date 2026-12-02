"""Build both public HTTP origins from publishable case data and shared layouts."""

import json
from html import escape
from pathlib import Path
from string import Template


def render(root: Path) -> None:
    layouts = Path(__file__).with_name("templates")
    publications = json.loads((root / "publishers.json").read_text())
    for origin, layout, key in (
        ("public", "registry.html", "registry_id"),
        ("company", "company.html", "website_id"),
    ):
        template = Template((layouts / layout).read_text())
        (root / origin).mkdir(exist_ok=True)
        for company in publications:
            page = template.substitute({field: escape(value) for field, value in company.items()})
            (root / origin / f"{company[key]}.html").write_text(page)


if __name__ == "__main__":
    render(Path("/publications"))
