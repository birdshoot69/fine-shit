"""The Colab layer: shell syntax, the remote launcher, and the evaluation wrapper."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
COLAB = REPO / "colab"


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


def test_evaluation_script_help():
    completed = subprocess.run(
        [sys.executable, str(COLAB / "run_evaluation.py"), "--help"],
        cwd=REPO,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert completed.returncode == 0, completed.stderr
    for fragment in ("--smoke-test", "--teams", "--workdir", "--config"):
        assert fragment in completed.stdout, fragment
    assert "holdout" in completed.stdout.lower()


def test_launcher_uses_the_colab_run_command():
    text = (COLAB / "run_on_colab.sh").read_text(encoding="utf-8")
    assert "colab " in text and " run" in text
    assert "--gpu" in text
    assert "colab/run_evaluation.py" in text
    assert "results.tar.gz" in text


def test_launcher_dry_run_lists_the_colab_command():
    completed = subprocess.run(
        ["bash", str(COLAB / "run_on_colab.sh"), "--smoke-test"],
        cwd=REPO,
        capture_output=True,
        text=True,
        timeout=120,
        env=dict(os.environ, DRY_RUN="1"),
    )
    assert completed.returncode == 0, completed.stderr
    assert "colab run --gpu T4" in completed.stdout
    assert "colab/run_evaluation.py" in completed.stdout
    assert "--smoke-test" in completed.stdout


def test_evaluation_script_does_not_import_the_harness():
    import ast

    text = (COLAB / "run_evaluation.py").read_text(encoding="utf-8")
    modules = set()
    for node in ast.walk(ast.parse(text)):
        if isinstance(node, ast.Import):
            modules.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            modules.add(node.module.split(".")[0])
    assert "hackathon_eval" not in modules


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


def test_run_eval_passes_validate_through(tmp_path):
    log = tmp_path / "args.log"
    fake = tmp_path / "python"
    fake.write_text(f'#!/usr/bin/env bash\nprintf "%s\\n" "$@" >> {log}\n')
    fake.chmod(0o755)
    completed = _run(
        "run_eval.sh",
        "validate",
        "submissions/team_example/submission.yaml",
        env=dict(os.environ, PYTHON=str(fake)),
    )
    assert completed.returncode == 0, completed.stderr
    arguments = log.read_text().split()
    assert arguments[:3] == ["-m", "hackathon_eval.cli", "validate"]
    assert arguments[arguments.index("--config") + 1] == "configs/challenge.colab-t4.yaml"
    assert arguments[-1] == "submissions/team_example/submission.yaml"


def test_run_eval_validate_all_skips_template_directories(tmp_path):
    log = tmp_path / "args.log"
    fake = tmp_path / "python"
    fake.write_text(f'#!/usr/bin/env bash\nprintf "%s\\n" "$@" >> {log}\n')
    fake.chmod(0o755)
    completed = _run("run_eval.sh", "validate-all", env=dict(os.environ, PYTHON=str(fake)))
    assert completed.returncode == 0, completed.stderr
    logged = log.read_text()
    assert "submissions/team_example/submission.yaml" in logged
    assert "_template" not in logged


def test_setup_colab_never_prepares_the_split():
    """The split comes from the published artifact (ensure_data), not from the VM setup."""
    text = (COLAB / "setup_colab.sh").read_text(encoding="utf-8")
    assert "hackathon_eval.data prepare" not in text
    assert "data/split_manifest.json" not in text


def test_setup_colab_pins_the_grading_stack():
    """inspect_evals is installed from a commit sha, not a moving ref."""
    text = (COLAB / "setup_colab.sh").read_text(encoding="utf-8")
    assert "inspect_evals.git@463b5bd38e1b2c537a9ba771770912e248cc5882" in text
    assert "#subdirectory=packages/livebench" in text


def test_launcher_forwards_and_redacts_judge_env(monkeypatch, tmp_path):
    """HF_TOKEN/DATA_TAG ride --env to the VM; the printed command shows neither value."""
    monkeypatch.setenv("HF_TOKEN", "hf_secret_test_token")
    monkeypatch.setenv("DATA_TAG", "split-v1")
    completed = subprocess.run(
        ["bash", str(COLAB / "run_on_colab.sh"), "--smoke-test"],
        cwd=REPO,
        capture_output=True,
        text=True,
        timeout=120,
        env=dict(os.environ, DRY_RUN="1"),
    )
    assert completed.returncode == 0, completed.stderr
    assert "HF_TOKEN=<redacted>" in completed.stdout
    assert "hf_secret_test_token" not in completed.stdout
    assert "--env DATA_TAG=split-v1" in completed.stdout


def test_launcher_without_envs_adds_no_env_flags():
    completed = subprocess.run(
        ["bash", str(COLAB / "run_on_colab.sh"), "--smoke-test"],
        cwd=REPO,
        capture_output=True,
        text=True,
        timeout=120,
        env={k: v for k, v in os.environ.items() if k not in ("HF_TOKEN", "DATA_TAG")}
        | {"DRY_RUN": "1"},
    )
    assert completed.returncode == 0, completed.stderr
    assert "--env" not in completed.stdout


def test_setup_colab_is_idempotent(tmp_path):
    stub_dir = tmp_path / "bin"
    stub_dir.mkdir()
    uv_log = tmp_path / "uv.log"
    uv_stub = stub_dir / "uv"
    uv_stub.write_text(f'#!/usr/bin/env bash\necho "$@" >> {uv_log}\nexit 0\n')
    uv_stub.chmod(0o755)
    venv = tmp_path / "venv"
    (venv / "bin").mkdir(parents=True)
    fake_python = venv / "bin" / "python"
    fake_python.write_text("#!/usr/bin/env bash\nexit 0\n")
    fake_python.chmod(0o755)
    environment = dict(
        os.environ,
        PATH=f"{stub_dir}:{os.environ['PATH']}",
        VENV=str(venv),
        SKIP_DATA="1",
    )

    first = _run("setup_colab.sh", env=environment)
    assert first.returncode == 0, first.stderr
    assert uv_log.is_file()
    assert "pip install" in uv_log.read_text()
    assert (venv / ".colab-setup").is_file()

    uv_log.unlink()
    second = _run("setup_colab.sh", env=environment)
    assert second.returncode == 0, second.stderr
    second_calls = uv_log.read_text() if uv_log.is_file() else ""
    assert "pip install" not in second_calls
    assert "already installed" in second.stdout
    assert (venv / ".colab-setup").is_file()


def test_setup_colab_replaces_a_broken_venv_directory(tmp_path):
    stub_dir = tmp_path / "bin"
    stub_dir.mkdir()
    uv_log = tmp_path / "uv.log"
    uv_stub = stub_dir / "uv"
    uv_stub.write_text(
        "#!/usr/bin/env bash\n"
        f'echo "$@" >> {uv_log}\n'
        'if [ "${1:-}" = "venv" ]; then\n'
        '  mkdir -p "$VENV/bin"\n'
        '  printf \'#!/usr/bin/env bash\\nexit 0\\n\' > "$VENV/bin/python"\n'
        '  chmod +x "$VENV/bin/python"\n'
        "fi\n"
        "exit 0\n"
    )
    uv_stub.chmod(0o755)
    venv = tmp_path / "venv"
    venv.mkdir()
    (venv / "junk").write_text("not a virtual environment")
    environment = dict(
        os.environ,
        PATH=f"{stub_dir}:{os.environ['PATH']}",
        VENV=str(venv),
        SKIP_DATA="1",
    )

    completed = _run("setup_colab.sh", env=environment)
    assert completed.returncode == 0, completed.stderr
    assert "venv --python 3.11" in uv_log.read_text()
    assert not (venv / "junk").is_file()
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


def test_evaluation_wrapper_streams_child_output(capsys):
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "colab_run_evaluation", COLAB / "run_evaluation.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    code = module.run(
        [sys.executable, "-c", "print('child progress line')"],
        REPO,
        check=False,
    )
    assert code == 0
    assert "child progress line" in capsys.readouterr().out
