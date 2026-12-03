from datetime import date

import pytest

from underwriting.cli import parse_options


@pytest.fixture
def config(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text('pdf = "example-repair-shop.pdf"\ndate = 2026-12-01\n')
    return path


def test_cli_default_uses_configured_application(config):
    assert parse_options([], config).pdf == "example-repair-shop.pdf"


def test_cli_as_of_override_selects_evidence_date(config):
    options = parse_options(["--date", "2026-11-01"], config)

    assert options.date == date(2026, 11, 1)


def test_cli_rejects_application_outside_fixture_directory(config):
    with pytest.raises(SystemExit):
        parse_options(["--pdf", "../other.pdf"], config)


def test_cli_pdf_overrides_configured_filename(config):
    assert parse_options(["--pdf", "another.pdf"], config).pdf == "another.pdf"


def test_cli_rejects_stage_selection(config):
    with pytest.raises(SystemExit):
        parse_options(["--stage", "scoring"], config)


def test_cli_timeout_enables_failure_demonstration(config):
    assert parse_options(["--timeout"], config).timeout
