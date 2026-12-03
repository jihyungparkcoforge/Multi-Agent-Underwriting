from datetime import date

import pytest

from underwriting.cli import parse_options


@pytest.fixture
def config(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text('pdf = "example-repair-shop.pdf"\ndate = 2026-12-01\n')
    return path


def test_cli_default_runs_through_recommendation(config):
    assert parse_options([], config).stage == "recommendation"


def test_cli_default_uses_configured_application(config):
    assert parse_options([], config).pdf == "example-repair-shop.pdf"


def test_cli_as_of_override_selects_evidence_date(config):
    options = parse_options(["--date", "2026-11-01"], config)

    assert options.date == date(2026, 11, 1)


@pytest.mark.parametrize("stage", ["enrichment", "scoring"], ids=["two-stages", "three-stages"])
def test_cli_timeout_requires_full_workflow(config, stage):
    with pytest.raises(SystemExit):
        parse_options(["--stage", stage, "--timeout"], config)


def test_cli_rejects_application_outside_fixture_directory(config):
    with pytest.raises(SystemExit):
        parse_options(["--pdf", "../other.pdf"], config)


def test_cli_pdf_overrides_configured_filename(config):
    assert parse_options(["--pdf", "another.pdf"], config).pdf == "another.pdf"


def test_cli_stage_selects_scoring_checkpoint(config):
    assert parse_options(["--stage", "scoring"], config).stage == "scoring"


def test_cli_timeout_enables_failure_demonstration(config):
    assert parse_options(["--timeout"], config).timeout
