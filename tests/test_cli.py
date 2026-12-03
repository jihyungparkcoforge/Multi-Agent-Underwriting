from datetime import date

import pytest

from underwriting.cli import parse_options


@pytest.fixture
def config(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text('application = "example-repair-shop.pdf"\nas_of = 2026-12-01\n')
    return path


def test_cli_default_runs_through_recommendation(config):
    assert parse_options([], config).until == "recommendation"


def test_cli_default_uses_configured_application(config):
    assert parse_options([], config).application == "example-repair-shop.pdf"


def test_cli_as_of_override_selects_evidence_date(config):
    options = parse_options(["--as-of", "2026-11-01"], config)

    assert options.as_of == date(2026, 11, 1)


@pytest.mark.parametrize("stage", ["enrichment", "scoring"], ids=["two-stages", "three-stages"])
def test_cli_timeout_requires_full_workflow(config, stage):
    with pytest.raises(SystemExit):
        parse_options(["--until", stage, "--simulate-scoring-timeout"], config)


def test_cli_rejects_application_outside_fixture_directory(config):
    with pytest.raises(SystemExit):
        parse_options(["--application", "../other.pdf"], config)
