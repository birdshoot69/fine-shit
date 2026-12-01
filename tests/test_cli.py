"""The five CLI commands exist, and the participant validate path fails readably."""

from __future__ import annotations

import json
import re

from typer.main import get_command
from typer.testing import CliRunner

from hackathon_eval.cli import app

runner = CliRunner()

_ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


def plain_help(*args: str) -> str:
    """Help text with styling removed and wrapping collapsed.

    Rich styles help output when it believes it is attached to a terminal, which
    GitHub Actions makes it believe. The rendered text must not decide whether the
    CLI contract holds.
    """
    result = runner.invoke(app, [*args, "--help"], terminal_width=200, color=False)
    assert result.exit_code == 0, result.output
    return " ".join(_ANSI.sub("", result.stdout).split())


def option_names(command: str) -> set:
    """Every option string a subcommand accepts, read from its parser."""
    sub = get_command(app).commands[command]
    names = set()
    for param in sub.params:
        names.update(getattr(param, "opts", ()))
        names.update(getattr(param, "secondary_opts", ()))
    return names


def test_help_lists_all_five_commands():
    text = plain_help()
    for command in ("validate", "baseline", "run", "run-all", "leaderboard"):
        assert command in text


def test_help_reports_the_version():
    assert "hackathon-eval 1.0.0" in plain_help()


def test_run_help_lists_its_flags():
    assert plain_help("run")
    names = option_names("run")
    for flag in ("--smoke-test", "--force", "--config", "--submissions-dir", "--output-dir"):
        assert flag in names


def test_run_all_help_lists_its_flags():
    assert plain_help("run-all")
    names = option_names("run-all")
    for flag in ("--smoke-test", "--force", "--continue-on-error", "--config", "--output-dir"):
        assert flag in names


def test_baseline_and_validate_help_work():
    for command in ("baseline", "validate", "leaderboard"):
        result = runner.invoke(app, [command, "--help"])
        assert result.exit_code == 0, result.output


def test_validate_team_example_fails_readably(tmp_path):
    result = runner.invoke(
        app,
        ["validate", "submissions/team_example/submission.yaml", "--output-dir", str(tmp_path)],
    )
    assert result.exit_code == 1
    assert "MODEL_PATH_NOT_FOUND" in result.stdout
    assert "Traceback" not in result.stdout
    payload = json.loads((tmp_path / "runs" / "team_example" / "result.json").read_text())
    assert payload["status"] == "FAILED_VALIDATION"
    assert payload["error"]["reason"] == "MODEL_PATH_NOT_FOUND"


def test_validate_template_fails_readably(tmp_path):
    result = runner.invoke(
        app,
        ["validate", "submissions/_template/submission.yaml", "--output-dir", str(tmp_path)],
    )
    assert result.exit_code == 1
    assert "Traceback" not in result.stdout


def test_run_all_refuses_without_a_baseline(tmp_path):
    result = runner.invoke(
        app,
        ["run-all", "--output-dir", str(tmp_path), "--submissions-dir", "submissions"],
    )
    assert result.exit_code != 0
    assert "baseline" in result.output.lower()


def test_leaderboard_without_a_baseline_is_a_clean_error(tmp_path):
    result = runner.invoke(app, ["leaderboard", "--output-dir", str(tmp_path)])
    assert result.exit_code == 1
    assert "baseline" in result.output.lower()
    assert "Traceback" not in result.stdout


def test_bad_config_is_a_clean_error(tmp_path):
    broken = tmp_path / "broken.yaml"
    broken.write_text("challenge: {}\n")
    result = runner.invoke(
        app, ["validate", "submissions/_template/submission.yaml", "--config", str(broken)]
    )
    assert result.exit_code == 2
    assert "config error" in result.output


def test_missing_manifest_is_a_clean_error(tmp_path):
    result = runner.invoke(
        app,
        ["validate", "submissions/nope/submission.yaml", "--output-dir", str(tmp_path)],
    )
    assert result.exit_code == 1
    assert "file not found" in result.stdout
    assert "Traceback" not in result.stdout
