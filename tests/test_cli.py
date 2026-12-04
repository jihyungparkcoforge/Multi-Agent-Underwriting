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


def test_cli_without_configured_date_uses_today_as_review_date(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text('pdf = "example-repair-shop.pdf"')
    day = date(2030, 1, 6)

    options = parse_options([], path, today=lambda: day)

    assert options.date == day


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


@pytest.mark.parametrize(
    ("contents", "message"),
    [
        pytest.param("invalid TOML", "Invalid configuration", id="broken-toml"),
        pytest.param('pdf = "a.pdf"\ndate = "yesterday"', "TOML date", id="string-date"),
    ],
)
def test_cli_invalid_configuration_explains_error(tmp_path, capsys, contents, message):
    config = tmp_path / "config.toml"
    config.write_text(contents)

    with pytest.raises(SystemExit, check=lambda _: message in capsys.readouterr().err):
        parse_options([], config)


def test_module_entrypoint_writes_review_report_for_unreadable_pdf(tmp_path, monkeypatch):
    import json
    import runpy
    import sys

    from underwriting import cli

    # Dummy credentials construct real clients. PDF validation runs before any model call.
    monkeypatch.setenv("GEMINI_API_KEY", "unit-test-key")
    monkeypatch.setenv("ANTHROPIC_FOUNDRY_RESOURCE", "test-insurer")
    monkeypatch.setenv("ANTHROPIC_FOUNDRY_API_KEY", "unit-test-key")
    monkeypatch.setenv("FOUNDRY_MODEL", "test-model")
    monkeypatch.setenv("MOCK_WEB_URL", "http://localhost.invalid")
    monkeypatch.setenv("LANGSMITH_TRACING", "false")
    monkeypatch.setattr(cli, "ROOT", tmp_path)
    monkeypatch.setattr(sys, "argv", ["underwriting", "--pdf", "unreadable.pdf"])
    documents = tmp_path / "data/pdf"
    documents.mkdir(parents=True)
    (documents / "unreadable.pdf").write_bytes(b"invalid")

    runpy.run_module("underwriting.__main__", run_name="__main__")

    (report,) = (tmp_path / "artifacts/recommendation-handoff").glob("*.json")
    assert json.loads(report.read_text())["recommendation"]["decision"] == "escalate"
