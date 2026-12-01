"""The Colab layer: script syntax, notebook wiring, and the two wrappers that matter."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
COLAB = REPO / "colab"
NOTEBOOK = COLAB / "hackathon_eval_colab.ipynb"


def _run(script: str, *arguments: str, env: dict[str, str] | None = None):
    return subprocess.run(
        ["bash", str(COLAB / script), *arguments],
        cwd=REPO,
        capture_output=True,
        text=True,
        timeout=120,
        env=env,
    )


@pytest.mark.parametrize("script", sorted(path.name for path in COLAB.glob("*.sh")))
def test_every_script_parses(script):
    completed = subprocess.run(["bash", "-n", str(COLAB / script)], capture_output=True, text=True)
    assert completed.returncode == 0, completed.stderr


def test_notebook_is_valid_json_with_cells():
    payload = json.loads(NOTEBOOK.read_text())
    assert payload["nbformat"] == 4
    assert len(payload["cells"]) >= 15
    assert {cell["cell_type"] for cell in payload["cells"]} == {"markdown", "code"}


def test_notebook_only_calls_repository_scripts():
    payload = json.loads(NOTEBOOK.read_text())
    joined = "\n".join(
        "".join(cell["source"]) for cell in payload["cells"] if cell["cell_type"] == "code"
    )
    for relative in (
        "colab/setup_colab.sh",
        "colab/run_eval.sh",
        "colab/check_runtime.sh",
        "colab/link_results.sh",
        "colab/check_server.py",
        "colab/env_report.py",
    ):
        assert relative in joined, relative
        assert (REPO / relative).is_file(), relative


def test_notebook_covers_the_documented_flow():
    payload = json.loads(NOTEBOOK.read_text())
    joined = "\n".join("".join(cell["source"]) for cell in payload["cells"])
    for fragment in (
        "Runtime -> Change runtime type -> T4 GPU",
        "compute capability",
        "git clone https://github.com/birdshoot69/fine-shit.git",
        "run_eval.sh baseline --smoke-test",
        "run_eval.sh run team_example --smoke-test",
        "run_eval.sh run-all",
        "run_eval.sh leaderboard",
        "LEADERBOARD.md",
        "same session",
    ):
        assert fragment in joined, fragment


def test_notebook_does_not_import_the_harness():
    payload = json.loads(NOTEBOOK.read_text())
    joined = "\n".join(
        "".join(cell["source"]) for cell in payload["cells"] if cell["cell_type"] == "code"
    )
    assert "from hackathon_eval" not in joined
    assert "import hackathon_eval" not in joined


def test_run_eval_rejects_an_unknown_command():
    completed = _run("run_eval.sh", "frobnicate", env=dict(os.environ, PYTHON=sys.executable))
    assert completed.returncode == 2
    assert "unknown command" in completed.stderr


def test_run_eval_requires_the_environment():
    completed = _run(
        "run_eval.sh", "baseline", env=dict(os.environ, PYTHON=str(REPO / "missing-python"))
    )
    assert completed.returncode == 1
    assert "setup_colab.sh" in completed.stderr


def test_run_eval_always_passes_the_t4_config(tmp_path):
    log = tmp_path / "args.log"
    fake = tmp_path / "python"
    fake.write_text(f'#!/usr/bin/env bash\nprintf "%s\\n" "$@" > {log}\n')
    fake.chmod(0o755)
    completed = _run("run_eval.sh", "leaderboard", env=dict(os.environ, PYTHON=str(fake)))
    assert completed.returncode == 0, completed.stderr
    arguments = log.read_text().split()
    assert arguments[:3] == ["-m", "hackathon_eval.cli", "leaderboard"]
    assert arguments[arguments.index("--config") + 1] == "configs/challenge.colab-t4.yaml"
    assert arguments[arguments.index("--output-dir") + 1] == "results"


def test_setup_colab_is_idempotent(tmp_path):
    stub_dir = tmp_path / "bin"
    stub_dir.mkdir()
    uv_log = tmp_path / "uv.log"
    uv_stub = stub_dir / "uv"
    uv_stub.write_text(f'#!/usr/bin/env bash\necho "$@" >> {uv_log}\nexit 0\n')
    uv_stub.chmod(0o755)
    venv = tmp_path / "venv"
    venv.mkdir()
    environment = dict(os.environ, PATH=f"{stub_dir}:{os.environ['PATH']}", VENV=str(venv))

    _run("setup_colab.sh", env=environment)
    assert uv_log.is_file()
    assert "pip install" in uv_log.read_text()
    assert (venv / ".colab-setup").is_file()

    uv_log.unlink()
    second = _run("setup_colab.sh", env=environment)
    second_calls = uv_log.read_text() if uv_log.is_file() else ""
    assert "pip install" not in second_calls
    assert "already installed" in second.stdout
    assert (venv / ".colab-setup").is_file()


def test_env_report_reads_the_demo_artifacts(tmp_path):
    from hackathon_eval.demo import run_demo

    run_demo(tmp_path)
    completed = subprocess.run(
        [
            sys.executable,
            str(COLAB / "env_report.py"),
            "--config",
            "configs/challenge.colab-t4.yaml",
            "--output-dir",
            str(tmp_path / "results"),
        ],
        cwd=REPO,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert completed.returncode == 0, completed.stderr
    output = completed.stdout
    assert "=== HACKATHON-EVAL ENVIRONMENT REPORT ===" in output
    assert "=== END ENVIRONMENT REPORT ===" in output
    assert "dtype float16" in output
    assert "team_alpha" in output
    assert "LEADERBOARD.md" in output
