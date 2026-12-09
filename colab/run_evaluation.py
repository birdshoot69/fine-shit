#!/usr/bin/env python3
"""Run the held-out evaluation on a fresh Colab VM.

This file is the payload for ``colab run`` (see ``colab/run_on_colab.sh``). It clones the
repository at a fixed ref, builds the Python 3.11 environment, downloads the frozen split
published on the Hugging Face Hub (``data_artifact`` in the challenge config) and verifies it,
starts vLLM once as a load check, then runs the full baseline, the batch, the leaderboard and
the environment report.

Full mode scores the holdout side of the published split. ``--smoke-test`` is only a quick
wiring check and must not be used for a judged score. A judged run requires ``HF_TOKEN`` with
read access to the private holdout repository; smoke mode falls back to a local regeneration
and says so loudly.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import shutil
import subprocess
import tarfile
import time
from pathlib import Path

DEFAULT_REPO = "https://github.com/birdshoot69/fine-shit.git"
DEFAULT_WORKDIR = Path("/content/fine-shit")
DEFAULT_CONFIG = "configs/challenge.colab-t4.yaml"
DEFAULT_OUTPUT = "results"
ARCHIVE_NAME = "results.tar.gz"


def log(message: str) -> None:
    print(f"\n== {message}", flush=True)


def fail(message: str) -> None:
    raise SystemExit(message)


def run(
    cmd: list[object],
    cwd: Path,
    *,
    check: bool = True,
    env: dict[str, str] | None = None,
    capture: bool = False,
) -> int | subprocess.CompletedProcess[str]:
    printable = " ".join(shlex.quote(str(part)) for part in cmd)
    print(f"$ {printable}", flush=True)
    if capture:
        return subprocess.run(
            [str(part) for part in cmd],
            cwd=str(cwd),
            env=env,
            text=True,
            capture_output=True,
            check=False,
        )

    # colab exec forwards Python-level stdout, not the OS-level stdout of a child
    # process. Read the child's output here and re-print it so the web job log sees
    # the harness stages, per-request progress, and install output as they happen.
    process = subprocess.Popen(
        [str(part) for part in cmd],
        cwd=str(cwd),
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        bufsize=1,
    )
    assert process.stdout is not None
    for line in process.stdout:
        print(line, end="", flush=True)
    returncode = process.wait()
    if check and returncode != 0:
        fail(f"command failed with exit {returncode}: {printable}")
    return returncode


def checkout(repo: str, ref: str, workdir: Path) -> None:
    if (workdir / ".git").is_dir():
        log(f"updating {workdir}")
        run(["git", "-C", workdir, "fetch", "--all", "--tags", "--prune"], workdir)
    else:
        if workdir.exists():
            shutil.rmtree(workdir)
        workdir.parent.mkdir(parents=True, exist_ok=True)
        log(f"cloning {repo}")
        run(["git", "clone", repo, str(workdir)], workdir.parent)

    code = run(["git", "-C", workdir, "checkout", "--force", ref], workdir, check=False)
    if code != 0:
        log(f"fetching {ref} directly")
        run(["git", "-C", workdir, "fetch", "origin", ref], workdir)
        run(["git", "-C", workdir, "checkout", "--force", "FETCH_HEAD"], workdir)
    head = run(["git", "-C", workdir, "rev-parse", "HEAD"], workdir, capture=True)
    assert isinstance(head, subprocess.CompletedProcess)
    print(f"commit: {head.stdout.strip()}")


def ensure_cuda_link(workdir: Path) -> None:
    """Give Triton's linker a ``libcuda.so`` when only the versioned driver file exists."""
    for candidate in (
        Path("/usr/lib/x86_64-linux-gnu/libcuda.so.1"),
        Path("/usr/local/cuda/lib64/libcuda.so.1"),
    ):
        if not candidate.is_file():
            continue
        stub = workdir / ".cuda-stub"
        stub.mkdir(parents=True, exist_ok=True)
        link = stub / "libcuda.so"
        if not link.exists():
            link.symlink_to(candidate)
        current = os.environ.get("LIBRARY_PATH")
        os.environ["LIBRARY_PATH"] = str(stub) + (os.pathsep + current if current else "")
        print(f"cuda linker stub: {link}")
        return


def holdout_paths(python: Path, workdir: Path, config: str) -> list[Path]:
    code = (
        "import json, sys\n"
        "from hackathon_eval.config import load_challenge\n"
        "c = load_challenge(sys.argv[1])\n"
        "print(json.dumps([c.benchmarks.livebench.holdout_ids_path,\n"
        "                  c.benchmarks.sanity_mmlu.holdout_ids_path]))\n"
    )
    completed = run([python, "-c", code, config], workdir, capture=True)
    assert isinstance(completed, subprocess.CompletedProcess)
    if completed.returncode != 0:
        fail("could not read the holdout paths:\n" + (completed.stderr or "").strip())
    return [Path(item) for item in json.loads(completed.stdout)]


def data_artifact(python: Path, workdir: Path, config: str) -> dict[str, str] | None:
    code = (
        "import json, sys\n"
        "from hackathon_eval.config import load_challenge\n"
        "c = load_challenge(sys.argv[1])\n"
        "a = c.data_artifact\n"
        "print(json.dumps(dict(a) if a is not None else None))\n"
    )
    completed = run([python, "-c", code, config], workdir, capture=True)
    assert isinstance(completed, subprocess.CompletedProcess)
    if completed.returncode != 0:
        fail(
            "could not read data_artifact from the config:\n"
            + (completed.stderr or "").strip()
        )
    return json.loads(completed.stdout)


def _print_holdout_counts(workdir: Path) -> None:
    manifest = workdir / "data/split_manifest.json"
    if not manifest.is_file():
        return
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    holdout = payload.get("counts", {}).get("by_source", {}).get("holdout", {})
    if holdout:
        summary = ", ".join(f"{name}={count}" for name, count in sorted(holdout.items()))
        print(f"holdout: {summary}")


def ensure_data(args: argparse.Namespace, python: Path, workdir: Path) -> None:
    """Get the split the run scores. Artifact first; a local regeneration is the fallback."""
    artifact = data_artifact(python, workdir, args.config)
    token = os.environ.get("HF_TOKEN")

    if artifact is not None:
        tag = os.environ.get("DATA_TAG") or artifact.get("tag") or "split-v1"
        if token:
            log(
                f"downloading the frozen split at tag {tag}: "
                f"{artifact['train_repo']} / {artifact['holdout_repo']}"
            )
            command = [
                python, "-m", "hackathon_eval.data", "download",
                "--config", args.config, "--output", "data",
            ]
            if tag != artifact.get("tag"):
                command += ["--tag", tag]
            run(command, workdir)
        elif args.smoke_test:
            print(
                "WARNING: HF_TOKEN is not set, so the published split cannot be downloaded. "
                "Smoke mode regenerates the split locally; smoke scores are not comparable "
                "and this run is not a holdout score."
            )
        else:
            fail(
                "judged runs score the published split named by data_artifact in the config, "
                "but HF_TOKEN is not set. Export HF_TOKEN (read access to "
                f"{artifact['holdout_repo']}) and re-run; see colab/README or "
                "docs/dataset-audit.md."
            )
        if args.smoke_test:
            print("smoke mode: item limits only; this is not a holdout score")
        _print_holdout_counts(workdir)
        return

    log("no data_artifact in the config; preparing the split locally (unpinned fallback)")
    manifest = workdir / "data/split_manifest.json"
    if not manifest.is_file():
        run(
            [python, "-m", "hackathon_eval.data", "prepare", "--challenge", args.config],
            workdir,
        )
    if not args.skip_data_verify:
        log("verifying the split")
        run([python, "-m", "hackathon_eval.data", "verify"], workdir)

    if args.smoke_test:
        print("smoke mode: item limits only; this is not a holdout score")
        return

    paths = holdout_paths(python, workdir, args.config)
    missing = [str(path) for path in paths if not (workdir / path).is_file()]
    if missing:
        fail(
            "full evaluation needs the holdout id files: "
            + ", ".join(missing)
            + ". The config's data_artifact delivers them on a judged run; without it the "
            "split must be prepared locally first."
        )

    if not manifest.is_file():
        fail("data prepare did not write data/split_manifest.json")
    _print_holdout_counts(workdir)


def shell_eval(workdir: Path, env: dict[str, str], *arguments: str) -> int:
    completed = run(
        ["bash", workdir / "colab/run_eval.sh", *arguments],
        workdir,
        env=env,
        check=False,
    )
    assert isinstance(completed, int)
    return completed


def write_report(
    args: argparse.Namespace, python: Path, workdir: Path
) -> int:
    completed = run(
        [
            python,
            workdir / "colab/env_report.py",
            "--config",
            args.config,
            "--output-dir",
            args.output_dir,
        ],
        workdir,
        capture=True,
    )
    assert isinstance(completed, subprocess.CompletedProcess)
    output = (completed.stdout or "") + (completed.stderr or "")
    print(output, flush=True)
    target = workdir / args.output_dir / "ENVIRONMENT_REPORT.txt"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(output, encoding="utf-8")
    print(f"wrote {target}")
    return completed.returncode


def archive_results(args: argparse.Namespace, workdir: Path) -> None:
    results = workdir / args.output_dir
    if not results.is_dir():
        print("no results directory to archive")
        return
    archive = workdir / ARCHIVE_NAME
    with tarfile.open(archive, "w:gz") as handle:
        handle.add(results, arcname=Path(args.output_dir).name)
    size_mib = archive.stat().st_size / (1024 * 1024)
    print(f"archive: {archive} ({size_mib:.1f} MiB)")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run the full held-out hackathon evaluation on a fresh Colab VM. "
            "Use colab/run_on_colab.sh on the local machine."
        )
    )
    parser.add_argument("--repo", default=DEFAULT_REPO, help="Public repository to clone.")
    parser.add_argument("--ref", default="main", help="Branch, tag or commit SHA to check out.")
    parser.add_argument("--workdir", default=str(DEFAULT_WORKDIR), help="Checkout directory.")
    parser.add_argument("--config", default=DEFAULT_CONFIG, help="Challenge config.")
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT, help="Artifact directory.")
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="5 LiveBench items per category and 10 MMLU items; not a holdout score.",
    )
    parser.add_argument(
        "--teams",
        nargs="+",
        help="Evaluate only these submissions instead of run-all.",
    )
    parser.add_argument("--skip-setup", action="store_true", help="Use an existing .venv.")
    parser.add_argument("--skip-runtime-check", action="store_true")
    parser.add_argument("--skip-data-verify", action="store_true")
    parser.add_argument("--skip-server-check", action="store_true")
    parser.add_argument("--skip-validate", action="store_true")
    parser.add_argument("--skip-baseline", action="store_true")
    parser.add_argument("--skip-batch", action="store_true")
    parser.add_argument("--skip-leaderboard", action="store_true")
    parser.add_argument("--no-report", action="store_true")
    parser.add_argument("--no-archive", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    started = time.monotonic()
    workdir = Path(args.workdir).expanduser().resolve()
    mode = "smoke" if args.smoke_test else "full holdout"

    print(f"repo:    {args.repo}")
    print(f"ref:     {args.ref}")
    print(f"workdir: {workdir}")
    print(f"mode:    {mode}")

    checkout(args.repo, args.ref, workdir)
    ensure_cuda_link(workdir)

    python = workdir / ".venv/bin/python"
    if not args.skip_runtime_check:
        log("runtime gate")
        run(["bash", workdir / "colab/check_runtime.sh"], workdir)

    if not args.skip_setup:
        log("setting up the Python 3.11 environment")
        run(["bash", workdir / "colab/setup_colab.sh"], workdir)
    if not python.is_file():
        fail(f"{python} is missing; run colab/setup_colab.sh first")

    ensure_data(args, python, workdir)

    if not args.skip_server_check:
        log("vLLM load check")
        run(
            [python, workdir / "colab/check_server.py", "--config", args.config],
            workdir,
        )

    env = os.environ.copy()
    env["CONFIG"] = args.config
    env["OUTPUT_DIR"] = args.output_dir

    failures: list[str] = []
    if not args.skip_validate:
        log("validating submissions")
        code = shell_eval(workdir, env, "validate-all")
        if code:
            print("validation failures are recorded; continuing to the GPU run")

    baseline_ok = True
    if not args.skip_baseline:
        log(f"{mode} baseline")
        baseline_args = ["baseline"]
        if args.smoke_test:
            baseline_args.append("--smoke-test")
        baseline_args.append("--force")
        code = shell_eval(workdir, env, *baseline_args)
        if code:
            failures.append(f"baseline exited {code}")
            baseline_ok = False

    if not baseline_ok:
        print("baseline failed; skipping the batch and leaderboard")
    elif not args.skip_batch:
        if args.teams:
            for team in args.teams:
                log(f"evaluating {team}")
                team_args = ["run", team]
                if args.smoke_test:
                    team_args.append("--smoke-test")
                team_args.append("--force")
                code = shell_eval(workdir, env, *team_args)
                if code:
                    failures.append(f"{team} exited {code}")
        else:
            log(f"{mode} batch")
            batch_args = ["run-all"]
            if args.smoke_test:
                batch_args.append("--smoke-test")
            batch_args.extend(["--force", "--continue-on-error"])
            code = shell_eval(workdir, env, *batch_args)
            if code:
                failures.append(f"run-all exited {code}")

    if baseline_ok and not args.skip_leaderboard:
        log("leaderboard")
        code = shell_eval(workdir, env, "leaderboard")
        if code:
            failures.append(f"leaderboard exited {code}")

    if not args.no_report:
        log("environment report")
        code = write_report(args, python, workdir)
        if code:
            failures.append(f"env_report exited {code}")

    if not args.no_archive:
        log("archiving results")
        archive_results(args, workdir)

    elapsed = time.monotonic() - started
    print(f"\nfinished in {elapsed / 60:.1f} minutes")
    if failures:
        print("FAILURES:")
        for failure in failures:
            print(f" - {failure}")
        return 1
    print("held-out evaluation completed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
