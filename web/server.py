#!/usr/bin/env python3
"""Simple hackathon web backend.

Serves the static site in ``web/``, stores submissions and imported harness results in a
server-side SQLite database, and launches the real harness as a subprocess:

- ``hackathon-eval validate`` when a submission is created or re-checked. Validation is CPU-only.
- ``colab/run_on_colab.sh`` for every validated submission. Evaluation is Colab-only: the
  backend syncs the submission to a temporary ref and runs the full baseline + submission
  pipeline on a T4. The local server never runs vLLM or scores a model.

The harness remains the source of truth. This server moves files, records status, dispatches the
Colab batch, and imports ``results/runs/<team>/result.json`` into the leaderboard.
"""

from __future__ import annotations

import cgi
import hashlib
import json
import os
import re
import shlex
import shutil
import sqlite3
import subprocess
import sys
import threading
import time
from datetime import UTC, datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import yaml

WEB_DIR = Path(__file__).resolve().parent
REPO_ROOT = WEB_DIR.parent
SUBMISSIONS_DIR = REPO_ROOT / "submissions"
RESULTS_DIR = REPO_ROOT / "results"
DATA_DIR = WEB_DIR / "data"
DB_PATH = Path(os.environ.get("HACKATHON_DB", DATA_DIR / "hackathon.sqlite"))
CONFIG_PATH = Path(
    os.environ.get("CHALLENGE_CONFIG", REPO_ROOT / "configs" / "challenge.colab-t4.yaml")
)
HOST = os.environ.get("HOST", "127.0.0.1")
PORT = int(os.environ.get("PORT", "8080"))
MAX_UPLOAD_BYTES = int(os.environ.get("MAX_UPLOAD_BYTES", str(10 * 1024**3)))
TEAM_RE = re.compile(r"^[a-z0-9_]+$")
REVISION_RE = re.compile(r"^[0-9a-f]{7,40}$")
SUBMISSION_TYPES = {"merged_hf", "local_weights", "lora_adapter"}
ACTIVE_STATUSES = {"PENDING", "CHECKING", "RUNNING", "QUEUED", "VALIDATED"}
IN_FLIGHT_STATUSES = {"CHECKING", "RUNNING", "QUEUED", "VALIDATED"}
RESTART_DETAIL = "server restarted during a job; re-check or evaluate"
MISSING_RESULT_DETAIL = "result file is missing; re-check or evaluate"
# Evaluation attempts per submission, counting the first run. A server restart re-queues an
# interrupted job and a transient Colab failure is retried, both within this budget.
MAX_COLAB_ATTEMPTS = max(1, int(os.environ.get("EVAL_MAX_ATTEMPTS", "3")))
RETRY_DELAY_SEC = max(0.0, float(os.environ.get("EVAL_RETRY_DELAY_SEC", "30")))
ANSI_RE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")

_jobs: dict[str, str] = {}
_jobs_lock = threading.Lock()
_colab_jobs: dict[str, str] = {}
_colab_lock = threading.Lock()


def utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def process_token(pid: int | None = None) -> str:
    """Identity of a server process: pid plus its kernel start time.

    The start time keeps a recycled pid from being mistaken for the process that owns a
    running job.
    """
    pid = os.getpid() if pid is None else pid
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        return f"{pid}:{fields[19]}"  # field 22 of /proc/<pid>/stat: process start time
    except (OSError, IndexError):
        return f"{pid}:"


INSTANCE_TOKEN = process_token()


def owner_alive(token: str | None) -> bool:
    """Whether the server process that recorded a job's ``job_owner`` token still runs."""
    if not token:
        return False
    if token == INSTANCE_TOKEN:
        return True
    pid_text, _, start = token.partition(":")
    return bool(start) and pid_text.isdigit() and process_token(int(pid_text)) == token


def elapsed_sec(started_at: str | None) -> float | None:
    if not started_at:
        return None
    try:
        started = datetime.fromisoformat(started_at)
    except ValueError:
        return None
    return round(max(0.0, (datetime.now(UTC) - started).total_seconds()), 1)


class ApiError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status
        self.message = message


def connect() -> sqlite3.Connection:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH, timeout=30)
    conn.row_factory = sqlite3.Row
    return conn


SUBMISSION_JOB_COLUMNS = {
    "job_owner": "TEXT",
    "job_started_at": "TEXT",
    "attempts": "INTEGER NOT NULL DEFAULT 0",
}


def init_db() -> None:
    with connect() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS submissions (
              team_id TEXT PRIMARY KEY,
              display_name TEXT NOT NULL,
              technique TEXT NOT NULL,
              submission_type TEXT NOT NULL,
              model_source TEXT NOT NULL,
              revision TEXT,
              system_prompt TEXT,
              notes TEXT,
              files TEXT NOT NULL DEFAULT '[]',
              weights_bytes INTEGER NOT NULL DEFAULT 0,
              fingerprint TEXT,
              status TEXT NOT NULL DEFAULT 'PENDING',
              detail TEXT,
              created_at TEXT NOT NULL,
              updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS results (
              team_id TEXT PRIMARY KEY,
              payload TEXT NOT NULL,
              updated_at TEXT NOT NULL
            );
            """
        )
        existing_columns = {row[1] for row in conn.execute("PRAGMA table_info(submissions)")}
        for column, declaration in SUBMISSION_JOB_COLUMNS.items():
            if column not in existing_columns:
                conn.execute(f"ALTER TABLE submissions ADD COLUMN {column} {declaration}")
    import_results()


def row_to_submission(row: sqlite3.Row) -> dict:
    return {
        "team_id": row["team_id"],
        "display_name": row["display_name"],
        "technique": row["technique"],
        "submission_type": row["submission_type"],
        "model_source": row["model_source"],
        "revision": row["revision"],
        "system_prompt": row["system_prompt"],
        "notes": row["notes"],
        "files": json.loads(row["files"] or "[]"),
        "weights_bytes": row["weights_bytes"],
        "fingerprint": row["fingerprint"],
        "status": row["status"],
        "detail": row["detail"],
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
        "attempts": row["attempts"] or 0,
        "job_owner": row["job_owner"],
        "job_started_at": row["job_started_at"],
        "elapsed_sec": (
            elapsed_sec(row["job_started_at"]) if row["status"] in ACTIVE_STATUSES else None
        ),
    }


def result_payload(payload_text: str) -> dict:
    payload = json.loads(payload_text)
    if not isinstance(payload, dict):
        raise ValueError("result.json is not an object")
    return payload


def read_results() -> list[dict]:
    with connect() as conn:
        rows = conn.execute("SELECT team_id, payload FROM results").fetchall()
    results = []
    for row in rows:
        try:
            payload = result_payload(row["payload"])
        except (TypeError, ValueError, json.JSONDecodeError):
            continue
        payload.setdefault("team_id", row["team_id"])
        results.append(payload)
    return results


def read_submissions() -> list[dict]:
    with connect() as conn:
        rows = conn.execute("SELECT * FROM submissions ORDER BY created_at DESC").fetchall()
    return [row_to_submission(row) for row in rows]


def read_submission(team_id: str) -> dict | None:
    with connect() as conn:
        row = conn.execute("SELECT * FROM submissions WHERE team_id = ?", (team_id,)).fetchone()
    return row_to_submission(row) if row else None


def read_result(team_id: str) -> dict | None:
    with connect() as conn:
        row = conn.execute("SELECT payload FROM results WHERE team_id = ?", (team_id,)).fetchone()
    if not row:
        return None
    try:
        payload = result_payload(row["payload"])
    except (TypeError, ValueError, json.JSONDecodeError):
        return None
    payload.setdefault("team_id", team_id)
    return payload


def delete_result_row(team_id: str) -> None:
    with connect() as conn:
        conn.execute("DELETE FROM results WHERE team_id = ?", (team_id,))


def set_status(
    team_id: str,
    status: str,
    detail: str | None = None,
    *,
    owner: bool = False,
    attempt: int | None = None,
) -> None:
    assignments = ["status = ?", "detail = ?", "updated_at = ?"]
    parameters: list[object] = [status, detail, utc_now()]
    if owner:
        assignments += ["job_owner = ?", "job_started_at = ?"]
        parameters += [INSTANCE_TOKEN, utc_now()]
    if attempt is not None:
        assignments.append("attempts = ?")
        parameters.append(attempt)
    parameters.append(team_id)
    with connect() as conn:
        conn.execute(
            f"UPDATE submissions SET {', '.join(assignments)} WHERE team_id = ?",
            parameters,
        )


def read_attempts(team_id: str) -> int:
    with connect() as conn:
        row = conn.execute(
            "SELECT attempts FROM submissions WHERE team_id = ?", (team_id,)
        ).fetchone()
    return int(row["attempts"] or 0) if row is not None else 0


def recover_interrupted_jobs(requeue: bool = True) -> list[str]:
    """Re-queue rows left behind by a server process that is gone.

    A row is stranded when no live process owns its recorded job. Rows owned by another
    running instance are left alone, so starting a second server cannot clobber a job that
    is still in flight. Stranded rows return to PENDING and, while the attempt budget
    allows it, are dispatched again: validation runs and a passing submission is evaluated
    again. Returns the re-queued team ids.
    """
    requeue_teams: list[str] = []
    with connect() as conn:
        rows = conn.execute(
            "SELECT team_id, status, detail, attempts, job_owner FROM submissions"
        ).fetchall()
    for row in rows:
        stranded = row["status"] in IN_FLIGHT_STATUSES or (
            row["status"] == "PENDING" and row["detail"] in (RESTART_DETAIL, MISSING_RESULT_DETAIL)
        )
        if not stranded or owner_alive(row["job_owner"]):
            continue
        attempts = int(row["attempts"] or 0)
        if attempts >= MAX_COLAB_ATTEMPTS:
            set_status(
                row["team_id"],
                "ERROR",
                f"interrupted by a server restart after {attempts} evaluation attempts; "
                "re-check manually",
            )
            continue
        set_status(
            row["team_id"],
            "PENDING",
            f"server restarted during a job; re-queued automatically "
            f"(next attempt {attempts + 1}/{MAX_COLAB_ATTEMPTS})",
        )
        requeue_teams.append(row["team_id"])
    if requeue:
        for team_id in requeue_teams:
            start_job(team_id)
    return requeue_teams


def upsert_submission(payload: dict) -> None:
    now = utc_now()
    with connect() as conn:
        conn.execute(
            """
            INSERT INTO submissions
              (team_id, display_name, technique, submission_type, model_source, revision,
               system_prompt, notes, files, weights_bytes, fingerprint, status, detail,
               created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                payload["team_id"],
                payload["display_name"],
                payload["technique"],
                payload["submission_type"],
                payload["model_source"],
                payload.get("revision"),
                payload.get("system_prompt"),
                payload.get("notes"),
                json.dumps(payload.get("files", [])),
                payload.get("weights_bytes", 0),
                payload.get("fingerprint"),
                payload.get("status", "PENDING"),
                payload.get("detail"),
                now,
                now,
            ),
        )


def upsert_result(team_id: str, payload: dict) -> None:
    payload = dict(payload)
    payload.setdefault("team_id", team_id)
    with connect() as conn:
        conn.execute(
            "INSERT INTO results (team_id, payload, updated_at) VALUES (?, ?, ?) "
            "ON CONFLICT(team_id) DO UPDATE SET payload = excluded.payload, "
            "updated_at = excluded.updated_at",
            (team_id, json.dumps(payload, indent=2), utc_now()),
        )
        status = str(payload.get("status") or "RUNTIME_ERROR")
        detail = None
        error = payload.get("error") or {}
        if isinstance(error, dict):
            detail = error.get("summary") or error.get("detail") or error.get("reason")
        if detail is None:
            # The result file carries no message. Keep a detail a previous import or job step
            # already recorded for the same status (e.g. "Colab evaluation finished") instead
            # of blanking it on every re-import.
            previous = conn.execute(
                "SELECT status, detail FROM submissions WHERE team_id = ?", (team_id,)
            ).fetchone()
            if previous is not None and previous["status"] == status and previous["detail"]:
                detail = previous["detail"]
        conn.execute(
            "UPDATE submissions SET status = ?, detail = ?, updated_at = ? WHERE team_id = ?",
            (status, detail, utc_now(), team_id),
        )


def import_result_file(path: Path, *, refresh_status: bool = True) -> dict | None:
    try:
        payload = result_payload(path.read_text(encoding="utf-8"))
    except (OSError, TypeError, ValueError, json.JSONDecodeError):
        return None
    team_id = str(payload.get("team_id") or path.parent.name)
    payload.setdefault("team_id", team_id)
    if not refresh_status and read_result(team_id) == payload:
        return payload
    upsert_result(team_id, payload)
    return payload


def import_results(*, refresh_status: bool = True) -> None:
    """Make the SQLite result cache match ``results/runs/*/result.json``.

    Files are the source of truth: a row whose file has disappeared is removed, so the web
    leaderboard cannot keep a score the harness has already dropped.
    """
    runs = RESULTS_DIR / "runs"
    if not runs.is_dir():
        return
    seen: set[str] = set()
    for path in sorted(runs.glob("*/result.json")):
        seen.add(path.parent.name)
        payload = import_result_file(path, refresh_status=refresh_status)
        if payload is not None:
            seen.add(str(payload.get("team_id") or path.parent.name))
    with connect() as conn:
        stale = [
            row["team_id"]
            for row in conn.execute("SELECT team_id FROM results").fetchall()
            if row["team_id"] not in seen
        ]
        for team_id in stale:
            conn.execute("DELETE FROM results WHERE team_id = ?", (team_id,))
            conn.execute(
                "UPDATE submissions SET status = 'PENDING', detail = ?, updated_at = ? "
                "WHERE team_id = ? AND status NOT IN ('CHECKING', 'RUNNING')",
                (MISSING_RESULT_DETAIL, utc_now(), team_id),
            )


def baseline_payload() -> dict | None:
    path = RESULTS_DIR / "baseline.json"
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


def leaderboard_payload() -> dict:
    import_results(refresh_status=False)
    results = read_results()
    submissions = read_submissions()
    by_team = {str(item.get("team_id")): item for item in results}
    scored = [item for item in results if item.get("status") == "SUCCESS"]
    pending = []
    for submission in submissions:
        team_id = submission["team_id"]
        result = by_team.get(team_id)
        # A submission is queued when it has never produced a result, or when a re-check or
        # re-evaluation is currently running (even if an older result is still displayed).
        if result is None or submission.get("status") in ACTIVE_STATUSES:
            pending.append(submission)
    pending_ids = {submission["team_id"] for submission in pending}
    failed = [
        item
        for item in results
        if item.get("status") != "SUCCESS" and str(item.get("team_id")) not in pending_ids
    ]
    def number(value):
        try:
            return float(value)
        except (TypeError, ValueError):
            return 0.0
    scored.sort(
        key=lambda item: (
            -number((item.get("scoring") or {}).get("composite_score")),
            -number((item.get("metrics") or {}).get("livebench_avg")),
            -number((item.get("metrics") or {}).get("retention_accuracy")),
            -number((item.get("metrics") or {}).get("median_tps")),
        )
    )
    return {
        "scored": scored,
        "failed": failed,
        "pending": pending,
        "submissions": submissions,
        "baseline": baseline_payload(),
        "counts": {
            "scored": len(scored),
            "failed": len(failed),
            "pending": len(pending),
        },
        "updated_at": utc_now(),
    }


def cli_command() -> list[str]:
    override = os.environ.get("HACKATHON_EVAL")
    if override:
        return shlex.split(override)
    venv_cli = REPO_ROOT / ".venv" / "bin" / "hackathon-eval"
    if venv_cli.is_file():
        return [str(venv_cli)]
    return [sys.executable, "-m", "hackathon_eval.cli"]


def job_command(action: str, team_id: str) -> list[str]:
    base = cli_command()
    if action == "check":
        manifest = SUBMISSIONS_DIR / team_id / "submission.yaml"
        return base + [
            "validate",
            str(manifest),
            "--config",
            str(CONFIG_PATH),
            "--output-dir",
            str(RESULTS_DIR),
        ]
    raise ValueError(f"unknown action {action!r}")


def job_log_path(team_id: str, action: str) -> Path:
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    return DATA_DIR / "jobs" / f"{team_id}-{action}-{stamp}.log"


def tail(text: str, limit: int = 1200) -> str:
    lines = [line for line in text.splitlines() if line.strip()]
    filtered = [
        line
        for line in lines
        if "FutureWarning" not in line and not line.lstrip().startswith("import pynvml")
    ]
    text = "\n".join(filtered or lines).strip()
    return text[-limit:] if text else ""


def latest_job_log(team_id: str) -> Path | None:
    candidates = sorted(
        (DATA_DIR / "jobs").glob(f"{team_id}-*.log"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    return candidates[0] if candidates else None


def _run_stage(status: str, lines: list[str]) -> str:
    """The most specific stage visible in the log, falling back to the status."""
    terminal = {
        "SUCCESS": "Completed",
        "FAILED_VALIDATION": "Validation failed",
        "ERROR": "Failed",
        "RUNTIME_ERROR": "Evaluation failed",
        "SERVER_STARTUP_ERROR": "vLLM failed to start",
        "EVAL_TIMEOUT": "Evaluation timed out",
    }
    if status in terminal:
        return terminal[status]
    sections = {
        "== packaging results": "Packaging results",
        "== writing the leaderboard": "Writing the leaderboard",
        "== leaderboard": "Writing the leaderboard",
        "== evaluating ": "Running the submitted model",
        "== full holdout baseline": "Running the baseline",
        "== validating submissions": "Validating submissions",
        "== vLLM load check": "Loading vLLM (warm-up)",
        "== verifying the split": "Verifying the holdout split",
        "== setting up": "Installing the pinned runtime",
        "== runtime gate": "Checking the Colab runtime",
        "== cloning": "Cloning the repository",
    }
    for line in reversed(lines):
        if line.startswith("[stage]") or line.startswith("[progress]"):
            return line.split("]", 1)[1].strip()
        for marker, stage in sections.items():
            if line.startswith(marker):
                return stage
    return {
        "PENDING": "Waiting",
        "CHECKING": "Validating the submission",
        "VALIDATED": "Validation passed",
        "QUEUED": "Queued for Colab",
        "RUNNING": "Starting the Colab pipeline",
    }.get(status, status)


def job_log_payload(team_id: str, status: str, line_limit: int = 160) -> dict:
    path = latest_job_log(team_id)
    raw = ""
    updated_at = None
    if path is not None:
        raw = path.read_text(encoding="utf-8", errors="replace")
        updated_at = datetime.fromtimestamp(path.stat().st_mtime, UTC).isoformat(
            timespec="seconds"
        )
    cleaned = ANSI_RE.sub("", raw).replace("\r", "\n")
    lines = [line.rstrip() for line in cleaned.splitlines() if line.strip()]
    return {
        "team_id": team_id,
        "status": status,
        "stage": _run_stage(status, lines),
        "lines": lines[-max(1, min(line_limit, 500)) :],
        "log": path.name if path is not None else None,
        "updated_at": updated_at,
        "active": status in ACTIVE_STATUSES,
    }


def run_job(team_id: str) -> None:
    """Validate one submission, then start its direct Colab evaluation."""
    result_path = RESULTS_DIR / "runs" / team_id / "result.json"
    should_evaluate = False
    try:
        # A successful validation writes no result file. Clear a stale validation failure
        # so a fixed submission leaves the failed queue, but never drop a scored result.
        existing = read_result(team_id)
        if existing is not None and existing.get("status") == "FAILED_VALIDATION":
            result_path.unlink(missing_ok=True)
            delete_result_row(team_id)
        cmd = job_command("check", team_id)
        log_path = job_log_path(team_id, "check")
        log_path.parent.mkdir(parents=True, exist_ok=True)
        env = os.environ.copy()
        source = str(REPO_ROOT / "src")
        existing_pythonpath = env.get("PYTHONPATH")
        env["PYTHONPATH"] = source + (
            os.pathsep + existing_pythonpath if existing_pythonpath else ""
        )
        with log_path.open("w", encoding="utf-8") as log:
            completed = subprocess.run(
                cmd,
                cwd=str(REPO_ROOT),
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                text=True,
                check=False,
            )
        if result_path.exists():
            import_result_file(result_path)
            payload = read_result(team_id) or {}
            status = str(payload.get("status") or "FAILED_VALIDATION")
            error = payload.get("error") or {}
            detail = (
                error.get("summary") or error.get("detail") or error.get("reason")
                if isinstance(error, dict)
                else None
            ) or ("Validation passed" if completed.returncode == 0 else "Validation failed")
            set_status(team_id, status, detail)
        elif completed.returncode == 0:
            set_status(team_id, "VALIDATED", "Validation passed")
            should_evaluate = True
        else:
            log_tail = tail(log_path.read_text(encoding="utf-8"))
            set_status(
                team_id,
                "ERROR",
                f"Validation failed (exit {completed.returncode}): {log_tail}",
            )
    except Exception as exc:  # noqa: BLE001 - the UI needs a status, not a crash
        set_status(team_id, "ERROR", f"{type(exc).__name__}: {exc}")
    finally:
        with _jobs_lock:
            _jobs.pop(team_id, None)
    if should_evaluate:
        start_colab_submission(team_id)


def start_job(team_id: str) -> bool:
    with _jobs_lock:
        if team_id in _jobs:
            return False
        if read_submission(team_id) is None:
            return False
        _jobs[team_id] = "check"
    set_status(team_id, "CHECKING", "check started", owner=True)
    thread = threading.Thread(target=run_job, args=(team_id,), daemon=True)
    thread.start()
    return True


def _git(
    *arguments: str, env: dict[str, str] | None = None
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *arguments],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
        env=env,
    )


def colab_available_error() -> str | None:
    """Return why direct Colab evaluation cannot start, or None when it can."""
    if shutil.which("colab") is None:
        return "the Colab CLI is not installed; install google-colab-cli and authenticate it"
    status = _git("status", "--porcelain", "--untracked-files=no")
    if status.returncode != 0:
        return f"cannot read the worktree status: {status.stderr.strip()}"
    dirty = [
        line
        for line in status.stdout.splitlines()
        if line.strip()
        and not line[3:].strip().startswith(("results/", "submissions/"))
    ]
    if dirty:
        return "commit server code changes before running Colab evaluations"
    return None


def sync_submission_ref(team_id: str) -> tuple[str, str]:
    """Create and push a temporary commit that contains exactly one submission."""
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    index = DATA_DIR / f"git-index-{team_id}-{stamp}"
    index.parent.mkdir(parents=True, exist_ok=True)
    environment = os.environ.copy()
    environment["GIT_INDEX_FILE"] = str(index)
    try:
        read = _git("read-tree", "HEAD", env=environment)
        if read.returncode != 0:
            raise RuntimeError(f"git read-tree failed: {read.stderr.strip()}")
        add = _git("add", "-f", f"submissions/{team_id}", env=environment)
        if add.returncode != 0:
            raise RuntimeError(f"git add failed: {add.stderr.strip()}")
        tree = _git("write-tree", env=environment)
        if tree.returncode != 0:
            raise RuntimeError(f"git write-tree failed: {tree.stderr.strip()}")
        commit = _git(
            "commit-tree",
            tree.stdout.strip(),
            "-p",
            "HEAD",
            "-m",
            f"evaluate {team_id}",
        )
        if commit.returncode != 0:
            raise RuntimeError(f"git commit-tree failed: {commit.stderr.strip()}")
        commit_sha = commit.stdout.strip()
        branch = f"eval-{team_id}-{stamp}"
        pushed = _git("push", "origin", f"{commit_sha}:refs/heads/{branch}")
        if pushed.returncode != 0:
            raise RuntimeError(f"git push failed: {pushed.stderr.strip()}")
        return commit_sha, branch
    finally:
        index.unlink(missing_ok=True)


def run_colab_for_team(team_id: str, commit: str, branch: str) -> tuple[Path, Path]:
    """Run baseline + one submission on Colab and return the downloaded results and log."""
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    session = f"web-{team_id}-{stamp}"
    log_path = DATA_DIR / "jobs" / f"{team_id}-colab-{stamp}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    environment = os.environ.copy()
    environment.update(
        SESSION=session,
        ALLOW_DIRTY="1",
        ALLOW_UNPUSHED="1",
        DOWNLOAD="1",
        KEEP="0",
        REF=commit,
        GPU=environment.get("COLAB_GPU", "T4"),
        TIMEOUT=environment.get("COLAB_TIMEOUT", "43200"),
    )
    with log_path.open("w", encoding="utf-8") as log:
        subprocess.run(
            [
                "bash",
                str(REPO_ROOT / "colab/run_on_colab.sh"),
                "--teams",
                team_id,
            ],
            cwd=str(REPO_ROOT),
            env=environment,
            stdout=log,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
        )
    source = REPO_ROOT / "results-colab" / session / "results"
    if not source.is_dir():
        detail = tail(log_path.read_text(encoding="utf-8"))
        raise RuntimeError(f"the Colab run produced no results archive: {detail}")
    return source, log_path


def merge_colab_result(team_id: str, source: Path) -> None:
    result = source / "runs" / team_id / "result.json"
    if not result.is_file():
        raise RuntimeError(f"the Colab run produced no result for {team_id}")
    target = RESULTS_DIR / "runs" / team_id
    target.mkdir(parents=True, exist_ok=True)
    shutil.copytree(source / "runs" / team_id, target, dirs_exist_ok=True)
    baseline = source / "baseline.json"
    if baseline.is_file():
        shutil.copy2(baseline, RESULTS_DIR / "baseline.json")
    import_result_file(target / "result.json")
    payload = read_result(team_id) or {}
    error = payload.get("error") or {}
    detail = (
        error.get("summary") or error.get("detail") or error.get("reason")
        if isinstance(error, dict)
        else None
    ) or "Colab evaluation finished"
    set_status(team_id, str(payload.get("status") or "RUNTIME_ERROR"), detail)


def run_colab_job(team_id: str) -> None:
    """Run the Colab pipeline for one submission, retrying transient failures.

    Each attempt is counted in ``attempts``, so a job that was already re-queued by
    ``recover_interrupted_jobs`` keeps drawing from the same budget. A run that produced a
    result is never retried, even when that result records a failure; only a pipeline that
    died before producing a result file is.
    """
    branch: str | None = None
    try:
        commit, branch = sync_submission_ref(team_id)
        with _colab_lock:
            attempt = read_attempts(team_id)
            while attempt < MAX_COLAB_ATTEMPTS:
                attempt += 1
                set_status(
                    team_id,
                    "RUNNING",
                    f"Colab evaluation running (attempt {attempt}/{MAX_COLAB_ATTEMPTS})",
                    owner=True,
                    attempt=attempt,
                )
                try:
                    source, _log_path = run_colab_for_team(team_id, commit, branch)
                    merge_colab_result(team_id, source)
                    return
                except Exception as exc:  # noqa: BLE001 - retry or surface the failure
                    if attempt >= MAX_COLAB_ATTEMPTS:
                        raise
                    set_status(
                        team_id,
                        "RUNNING",
                        f"Colab evaluation failed (attempt {attempt}/{MAX_COLAB_ATTEMPTS}); "
                        f"retrying in {RETRY_DELAY_SEC * attempt:.0f}s: {exc}",
                    )
                    if RETRY_DELAY_SEC > 0:
                        time.sleep(RETRY_DELAY_SEC * attempt)
            set_status(
                team_id,
                "ERROR",
                f"Colab evaluation exhausted its {MAX_COLAB_ATTEMPTS} attempts",
            )
    except Exception as exc:  # noqa: BLE001 - the UI needs a status, not a crash
        set_status(team_id, "ERROR", f"Colab evaluation failed: {exc}")
    finally:
        if branch is not None:
            _git("push", "origin", "--delete", branch)
        with _jobs_lock:
            _colab_jobs.pop(team_id, None)


def start_colab_submission(team_id: str) -> bool:
    error = colab_available_error()
    if error is not None:
        set_status(team_id, "ERROR", error)
        return False
    with _jobs_lock:
        if team_id in _colab_jobs or read_submission(team_id) is None:
            return False
        _colab_jobs[team_id] = "colab"
    set_status(team_id, "QUEUED", "Colab evaluation queued", owner=True)
    thread = threading.Thread(target=run_colab_job, args=(team_id,), daemon=True)
    thread.start()
    return True


def safe_team_id(value: str) -> str:
    value = (value or "").strip()
    if not TEAM_RE.fullmatch(value):
        raise ApiError(400, "team_id must use lowercase letters, digits, and underscores only")
    return value


def generate_team_id(display_name: str) -> str:
    base = re.sub(r"[^a-z0-9]+", "_", display_name.strip().lower()).strip("_") or "team"
    candidate = base
    suffix = 2
    while read_submission(candidate) is not None or (SUBMISSIONS_DIR / candidate).exists():
        candidate = f"{base}_{suffix}"
        suffix += 1
    return candidate


def safe_relative_dir(value: str) -> Path:
    value = (value or "").strip()
    path = Path(value)
    if not value or not path.parts or path.is_absolute() or ".." in path.parts:
        raise ApiError(400, "model_source must be a relative path inside the submission")
    return path


def safe_filename(value: str) -> str:
    name = Path(value or "").name
    if not name or name in {".", ".."}:
        raise ApiError(400, "uploaded file has no usable name")
    if not name.lower().endswith((".safetensors", ".json", ".txt")):
        raise ApiError(400, f"{name}: only .safetensors, .json and .txt files are accepted")
    return name


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_multipart(
    handler: BaseHTTPRequestHandler,
) -> tuple[dict[str, str], list[tuple[str, cgi.FieldStorage]]]:
    content_type = handler.headers.get("Content-Type", "")
    if "multipart/form-data" not in content_type:
        raise ApiError(400, "expected multipart/form-data")
    length = int(handler.headers.get("Content-Length") or 0)
    if length <= 0:
        raise ApiError(400, "empty request body")
    if length > MAX_UPLOAD_BYTES:
        raise ApiError(413, "upload is larger than MAX_UPLOAD_BYTES")
    form = cgi.FieldStorage(
        fp=handler.rfile,
        headers=handler.headers,
        environ={
            "REQUEST_METHOD": "POST",
            "CONTENT_TYPE": content_type,
            "CONTENT_LENGTH": str(length),
        },
    )
    fields: dict[str, str] = {}
    files: list[tuple[str, cgi.FieldStorage]] = []
    for key in form.keys():
        item = form[key]
        items = item if isinstance(item, list) else [item]
        for part in items:
            if part.filename:
                files.append((key, part))
            else:
                fields[key] = part.value
    return fields, files


def yaml_manifest(fields: dict[str, str]) -> dict:
    submission_type = fields.get("submission_type", "")
    if submission_type not in SUBMISSION_TYPES:
        raise ApiError(400, "submission_type must be merged_hf, local_weights, or lora_adapter")
    revision = (fields.get("revision") or "").strip().lower() or None
    model_source = (fields.get("model_source") or "").strip()
    if not model_source:
        raise ApiError(400, "model_source is required")
    is_hub = submission_type == "merged_hf" or (
        submission_type == "lora_adapter" and bool(revision)
    )
    if is_hub:
        if not revision or not REVISION_RE.fullmatch(revision):
            raise ApiError(
                400, "a Hub model needs a pinned revision of 7-40 lowercase hex characters"
            )
    elif revision:
        raise ApiError(400, "a local submission uses revision: null")
    manifest = {
        "display_name": (fields.get("display_name") or "").strip(),
        "technique": (fields.get("technique") or "").strip(),
        "submission_type": submission_type,
        "model_source": model_source,
        "revision": revision,
        "system_prompt": (fields.get("system_prompt") or "").strip() or None,
        "notes": (fields.get("notes") or "").strip() or None,
    }
    if not manifest["display_name"] or not manifest["technique"]:
        raise ApiError(400, "display_name and technique are required")
    if manifest["system_prompt"] and len(manifest["system_prompt"]) > 512:
        raise ApiError(400, "system_prompt must be 512 characters or fewer")
    return manifest


def upload_requirement_error(
    submission_type: str, is_local: bool, names: list[str]
) -> str | None:
    lower = [name.lower() for name in names]
    if submission_type == "local_weights":
        if "config.json" not in lower:
            return "local_weights needs config.json"
        if not any(name.endswith(".safetensors") for name in lower):
            return "local_weights needs at least one .safetensors file"
        if "tokenizer_config.json" not in lower:
            return "local_weights needs tokenizer_config.json so vLLM can serve it"
        if "tokenizer.json" not in lower:
            return "local_weights needs tokenizer.json so vLLM can serve it"
    if submission_type == "lora_adapter" and is_local:
        if "adapter_config.json" not in lower:
            return "a local lora_adapter needs adapter_config.json"
        if not any(re.fullmatch(r"adapter_model.*\.safetensors", name) for name in lower):
            return "a local lora_adapter needs adapter_model*.safetensors"
    return None


def create_submission(handler: BaseHTTPRequestHandler) -> dict:
    fields, uploads = parse_multipart(handler)
    manifest = yaml_manifest(fields)
    submission_type = manifest["submission_type"]
    team_id = generate_team_id(manifest["display_name"])
    team_dir = SUBMISSIONS_DIR / team_id

    is_local = submission_type == "local_weights" or (
        submission_type == "lora_adapter" and not manifest["revision"]
    )
    try:
        if is_local:
            relative = safe_relative_dir(manifest["model_source"])
            manifest["model_source"] = relative.as_posix()
            destination_dir = team_dir / relative
        else:
            destination_dir = team_dir / "uploads"
        destination_dir.mkdir(parents=True, exist_ok=False)

        saved_files = []
        total = 0
        for _key, part in uploads:
            name = safe_filename(part.filename)
            target = destination_dir / name
            if target.exists():
                raise ApiError(400, f"duplicate uploaded filename {name}")
            with target.open("wb") as output:
                while True:
                    chunk = part.file.read(1024 * 1024)
                    if not chunk:
                        break
                    total += len(chunk)
                    if total > MAX_UPLOAD_BYTES:
                        raise ApiError(413, "upload is larger than MAX_UPLOAD_BYTES")
                    output.write(chunk)
            saved_files.append(
                {"name": name, "size": target.stat().st_size, "sha256": sha256_file(target)}
            )

        error = upload_requirement_error(
            submission_type, is_local, [item["name"] for item in saved_files]
        )
        if error:
            raise ApiError(400, error)

        manifest_text = yaml.safe_dump(manifest, sort_keys=False, allow_unicode=True)
        manifest_path = team_dir / "submission.yaml"
        manifest_path.write_text(manifest_text, encoding="utf-8")
        digest = hashlib.sha256(manifest_text.encode("utf-8"))
        for item in sorted(saved_files, key=lambda entry: entry["name"]):
            digest.update(f"{item['name']}:{item['size']}:{item['sha256']}".encode())
        upsert_submission(
            {
                **manifest,
                "team_id": team_id,
                "files": saved_files,
                "weights_bytes": total,
                "fingerprint": f"sha256:{digest.hexdigest()}",
                "status": "PENDING",
                "detail": "Submitted; checking queued",
            }
        )
    except Exception:
        shutil.rmtree(team_dir, ignore_errors=True)
        raise

    start_job(team_id)
    return {"team_id": team_id, "status": "CHECKING", "manifest": manifest}


def delete_submission(team_id: str) -> None:
    team_id = safe_team_id(team_id)
    with _jobs_lock:
        if team_id in _colab_jobs:
            raise ApiError(409, f"{team_id} has a Colab evaluation running")
        if team_id in _jobs:
            raise ApiError(
                409,
                f"{team_id} has a running {_jobs[team_id]} job; wait for it to finish",
            )
        with connect() as conn:
            conn.execute("DELETE FROM submissions WHERE team_id = ?", (team_id,))
            conn.execute("DELETE FROM results WHERE team_id = ?", (team_id,))
        shutil.rmtree(RESULTS_DIR / "runs" / team_id, ignore_errors=True)
        team_dir = SUBMISSIONS_DIR / team_id
        if team_dir.is_dir():
            shutil.rmtree(team_dir)
    for log_path in (DATA_DIR / "jobs").glob(f"{team_id}-*.log"):
        log_path.unlink(missing_ok=True)


def serve_static(handler: BaseHTTPRequestHandler, path: str) -> None:
    relative = path.lstrip("/") or "index.html"
    target = (WEB_DIR / relative).resolve()
    try:
        target.relative_to(WEB_DIR.resolve())
    except ValueError:
        handler.send_error(HTTPStatus.FORBIDDEN)
        return
    try:
        target.relative_to(DATA_DIR.resolve())
    except ValueError:
        pass
    else:
        handler.send_error(HTTPStatus.NOT_FOUND)
        return
    if not target.is_file():
        handler.send_error(HTTPStatus.NOT_FOUND)
        return
    body = target.read_bytes()
    import mimetypes
    content_type = mimetypes.guess_type(str(target))[0] or "application/octet-stream"
    handler.send_response(HTTPStatus.OK)
    handler.send_header("Content-Type", content_type)
    handler.send_header("Content-Length", str(len(body)))
    handler.send_header("Cache-Control", "no-store")
    handler.end_headers()
    handler.wfile.write(body)


class Handler(BaseHTTPRequestHandler):
    server_version = "HackathonWeb/1.0"

    def log_message(self, fmt: str, *args) -> None:
        print(f"[web] {fmt % args}")

    def send_json(self, status: int, payload: dict) -> None:
        body = json.dumps(payload, indent=2).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def api_error(self, exc: ApiError) -> None:
        self.send_json(exc.status, {"error": exc.message})

    def do_GET(self) -> None:
        path = urlparse(self.path).path
        if path == "/api/leaderboard":
            try:
                self.send_json(200, leaderboard_payload())
            except Exception as exc:  # noqa: BLE001
                self.send_json(500, {"error": f"{type(exc).__name__}: {exc}"})
            return
        if path == "/api/export":
            if not DB_PATH.is_file():
                self.send_error(404, "database not created yet")
                return
            body = DB_PATH.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "application/vnd.sqlite3")
            self.send_header("Content-Disposition", "attachment; filename=hackathon.sqlite")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if path.startswith("/api/submissions/") and path.endswith("/log"):
            parts = path.strip("/").split("/")
            if len(parts) != 4:
                self.api_error(ApiError(404, "not found"))
                return
            team_id = safe_team_id(parts[2])
            submission = read_submission(team_id)
            if not submission:
                self.api_error(ApiError(404, f"submission {team_id} not found"))
                return
            query = parse_qs(urlparse(self.path).query)
            try:
                line_limit = int(query.get("lines", ["160"])[0])
            except ValueError:
                line_limit = 160
            status = str(submission.get("status") or "PENDING")
            self.send_json(200, job_log_payload(team_id, status, line_limit))
            return
        if path.startswith("/api/submissions/"):
            team_id = safe_team_id(path.rsplit("/", 1)[-1])
            submission = read_submission(team_id)
            if not submission:
                self.api_error(ApiError(404, f"submission {team_id} not found"))
                return
            self.send_json(200, {"submission": submission, "result": read_result(team_id)})
            return
        if path == "/api/submissions":
            self.send_json(200, {"submissions": read_submissions()})
            return
        serve_static(self, path)

    def do_POST(self) -> None:
        path = urlparse(self.path).path
        try:
            if path == "/api/submissions":
                result = create_submission(self)
                self.send_json(202, result)
                return
            if path.startswith("/api/submissions/"):
                parts = path.strip("/").split("/")
                team_id = safe_team_id(parts[2])
                action = parts[3] if len(parts) > 3 else ""
                if action not in {"check", "evaluate"}:
                    raise ApiError(404, "unknown action")
                if read_submission(team_id) is None:
                    raise ApiError(404, f"submission {team_id} not found")
                if action == "evaluate":
                    raise ApiError(
                        410,
                        "evaluation starts automatically after validation and runs on Colab",
                    )
                started = start_job(team_id)
                self.send_json(
                    202,
                    {"team_id": team_id, "status": "CHECKING" if started else "BUSY"},
                )
                return
            raise ApiError(404, "not found")
        except ApiError as exc:
            self.api_error(exc)
        except Exception as exc:  # noqa: BLE001
            self.send_json(500, {"error": f"{type(exc).__name__}: {exc}"})

    def do_DELETE(self) -> None:
        path = urlparse(self.path).path
        if path.startswith("/api/submissions/"):
            try:
                team_id = safe_team_id(path.rsplit("/", 1)[-1])
                delete_submission(team_id)
                self.send_json(200, {"team_id": team_id, "status": "DELETED"})
            except ApiError as exc:
                self.api_error(exc)
            except Exception as exc:  # noqa: BLE001
                self.send_json(500, {"error": f"{type(exc).__name__}: {exc}"})
            return
        self.send_error(404)


def main() -> int:
    init_db()
    server = ThreadingHTTPServer((HOST, PORT), Handler)
    # Re-dispatch after the bind so a second server instance that fails to start cannot
    # spawn jobs while the running instance keeps working.
    for team_id in recover_interrupted_jobs(requeue=False):
        if start_job(team_id):
            print(f"re-queued interrupted evaluation for {team_id}")
    print(f"serving {WEB_DIR} at http://{HOST}:{PORT}")
    print(f"database {DB_PATH}")
    print(f"challenge config: {CONFIG_PATH}")
    print(f"validation command: {' '.join(cli_command())}")
    print("evaluation: automatic per-submission Colab pipeline via colab/run_on_colab.sh")
    if HOST not in {"127.0.0.1", "localhost", "::1", "::"}:
        print(
            f"warning: HOST={HOST} exposes submission, delete and evaluation endpoints "
            "without authentication"
        )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
