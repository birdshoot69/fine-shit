"""Tests for the local web backend's manifest, leaderboard, and cleanup paths."""

from __future__ import annotations

import importlib.util
import io
import json
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest

WEB_SERVER = Path(__file__).resolve().parents[1] / "web" / "server.py"

pytestmark = pytest.mark.filterwarnings("ignore:'cgi' is deprecated:DeprecationWarning")


def load_server() -> ModuleType:
    spec = importlib.util.spec_from_file_location("hackathon_web_server", WEB_SERVER)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture()
def server(tmp_path, monkeypatch):
    module = load_server()
    monkeypatch.setattr(module, "DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(module, "DB_PATH", tmp_path / "data" / "hackathon.sqlite")
    monkeypatch.setattr(module, "SUBMISSIONS_DIR", tmp_path / "submissions")
    monkeypatch.setattr(module, "RESULTS_DIR", tmp_path / "results")
    module.init_db()
    return module


def submission_payload(module: ModuleType, team_id: str) -> dict:
    manifest = module.yaml_manifest(
        {
            "display_name": "Team Test",
            "technique": "sft",
            "submission_type": "local_weights",
            "model_source": "weights",
            "revision": "",
            "system_prompt": "",
            "notes": "test",
        }
    )
    return {
        **manifest,
        "team_id": team_id,
        "files": [],
        "weights_bytes": 0,
        "fingerprint": "sha256:test",
        "status": "PENDING",
        "detail": "Submitted",
    }


def result_payload(team_id: str) -> dict:
    return {
        "team_id": team_id,
        "display_name": "Team Test",
        "technique": "sft",
        "status": "SUCCESS",
        "metrics": {
            "livebench_avg": 0.44,
            "format_compliance_rate": 0.95,
            "retention_accuracy": 0.84,
            "median_tps": 65.0,
        },
        "scoring": {"composite_score": 72.5, "livebench_delta": 0.09},
        "flags": [],
    }


def test_yaml_manifest_local_and_hub_rules(server):
    local = server.yaml_manifest(
        {
            "display_name": "Team",
            "technique": "sft",
            "submission_type": "local_weights",
            "model_source": "weights",
            "revision": "",
        }
    )
    assert local["revision"] is None
    assert local["system_prompt"] is None

    hub = server.yaml_manifest(
        {
            "display_name": "Team",
            "technique": "sft",
            "submission_type": "merged_hf",
            "model_source": "owner/repo",
            "revision": "A1B2C3D4E5F6",
        }
    )
    assert hub["revision"] == "a1b2c3d4e5f6"

    with pytest.raises(server.ApiError):
        server.yaml_manifest(
            {
                "display_name": "Team",
                "technique": "sft",
                "submission_type": "merged_hf",
                "model_source": "owner/repo",
                "revision": "",
            }
        )

    with pytest.raises(server.ApiError):
        server.yaml_manifest(
            {
                "display_name": "Team",
                "technique": "sft",
                "submission_type": "local_weights",
                "model_source": "weights",
                "revision": "a1b2c3d4e5f6",
            }
        )


def test_generate_team_id_uses_display_name(server):
    assert server.generate_team_id("Team Alpha!") == "team_alpha"
    (server.SUBMISSIONS_DIR / "team_alpha").mkdir(parents=True)
    assert server.generate_team_id("Team Alpha!") == "team_alpha_2"


def test_safe_names_reject_traversal(server):
    assert server.safe_team_id("team_alpha") == "team_alpha"
    for value in ("../team", "Team", "team-alpha", ""):
        with pytest.raises(server.ApiError):
            server.safe_team_id(value)

    assert server.safe_relative_dir("weights") == Path("weights")
    for value in ("", ".", "../weights", "/tmp/weights"):
        with pytest.raises(server.ApiError):
            server.safe_relative_dir(value)


def test_leaderboard_moves_submission_to_scored(server):
    server.upsert_submission(submission_payload(server, "team_test"))
    pending = server.leaderboard_payload()
    assert pending["counts"] == {"scored": 0, "failed": 0, "pending": 1}
    assert pending["pending"][0]["team_id"] == "team_test"

    result_dir = server.RESULTS_DIR / "runs" / "team_test"
    result_dir.mkdir(parents=True)
    (result_dir / "result.json").write_text(
        json.dumps(result_payload("team_test")), encoding="utf-8"
    )
    server.import_results()

    scored = server.leaderboard_payload()
    assert scored["counts"] == {"scored": 1, "failed": 0, "pending": 0}
    assert scored["scored"][0]["team_id"] == "team_test"
    assert scored["scored"][0]["scoring"]["composite_score"] == 72.5


def test_delete_removes_submission_files_and_rows(server):
    team_dir = server.SUBMISSIONS_DIR / "team_test" / "weights"
    team_dir.mkdir(parents=True)
    (team_dir / "model.safetensors").write_bytes(b"x")
    server.upsert_submission(submission_payload(server, "team_test"))

    server.delete_submission("team_test")

    assert not (server.SUBMISSIONS_DIR / "team_test").exists()
    assert server.read_submission("team_test") is None
    assert server.leaderboard_payload()["counts"] == {"scored": 0, "failed": 0, "pending": 0}


def test_upload_requirements_cover_tokenizer_files(server):
    base = ["config.json", "model.safetensors", "tokenizer_config.json"]
    assert server.upload_requirement_error("local_weights", True, base) is not None
    assert server.upload_requirement_error("local_weights", True, [*base, "tokenizer.json"]) is None
    assert (
        server.upload_requirement_error(
            "local_weights", True, ["config.json", "tokenizer_config.json", "tokenizer.json"]
        )
        is not None
    )
    assert (
        server.upload_requirement_error(
            "lora_adapter", True, ["adapter_config.json", "adapter_model.safetensors"]
        )
        is None
    )
    assert server.upload_requirement_error("merged_hf", False, []) is None


def test_safe_filename_accepts_tokenizer_text_assets(server):
    assert server.safe_filename("merges.txt") == "merges.txt"
    with pytest.raises(server.ApiError):
        server.safe_filename("pytorch_model.bin")


def test_check_keeps_a_scored_result(server, monkeypatch):
    team = "team_test"
    payload = result_payload(team)
    result_path = server.RESULTS_DIR / "runs" / team / "result.json"
    result_path.parent.mkdir(parents=True)
    result_path.write_text(json.dumps(payload), encoding="utf-8")
    server.upsert_submission({**submission_payload(server, team), "status": "SUCCESS"})
    server.upsert_result(team, payload)
    monkeypatch.setattr(
        server, "job_command", lambda action, team_id: [sys.executable, "-c", "pass"]
    )

    server.run_job(team)

    assert result_path.is_file()
    assert server.read_result(team)["status"] == "SUCCESS"
    assert server.read_submission(team)["status"] == "SUCCESS"
    assert [row["team_id"] for row in server.leaderboard_payload()["scored"]] == [team]


def test_check_clears_a_stale_validation_failure(server, monkeypatch):
    team = "team_test"
    failure = {"team_id": team, "status": "FAILED_VALIDATION", "error": {"summary": "bad config"}}
    result_path = server.RESULTS_DIR / "runs" / team / "result.json"
    result_path.parent.mkdir(parents=True)
    result_path.write_text(json.dumps(failure), encoding="utf-8")
    server.upsert_submission({**submission_payload(server, team), "status": "FAILED_VALIDATION"})
    server.upsert_result(team, failure)
    monkeypatch.setattr(
        server, "job_command", lambda action, team_id: [sys.executable, "-c", "pass"]
    )
    started = []
    monkeypatch.setattr(server, "start_colab_submission", lambda team_id: started.append(team_id))

    server.run_job(team)

    assert not result_path.exists()
    assert server.read_result(team) is None
    assert server.read_submission(team)["status"] == "VALIDATED"
    assert started == [team]
    board = server.leaderboard_payload()
    assert [row["team_id"] for row in board["pending"]] == [team]
    assert board["failed"] == []


def test_active_recheck_keeps_the_old_score_and_queues_the_team(server):
    team = "team_test"
    server.upsert_submission(submission_payload(server, team))
    payload = result_payload(team)
    result_path = server.RESULTS_DIR / "runs" / team / "result.json"
    result_path.parent.mkdir(parents=True)
    result_path.write_text(json.dumps(payload), encoding="utf-8")
    server.upsert_result(team, payload)
    server.set_status(team, "RUNNING", "evaluate started")

    board = server.leaderboard_payload()
    assert [row["team_id"] for row in board["scored"]] == [team]
    assert [row["team_id"] for row in board["pending"]] == [team]
    assert board["failed"] == []


def test_leaderboard_drops_a_missing_result_file(server):
    team = "team_test"
    server.upsert_submission(submission_payload(server, team))
    result_path = server.RESULTS_DIR / "runs" / team / "result.json"
    result_path.parent.mkdir(parents=True)
    result_path.write_text(json.dumps(result_payload(team)), encoding="utf-8")
    server.import_results()
    assert server.leaderboard_payload()["counts"]["scored"] == 1

    result_path.unlink()
    board = server.leaderboard_payload()

    assert board["counts"] == {"scored": 0, "failed": 0, "pending": 1}
    assert server.read_result(team) is None
    assert server.read_submission(team)["status"] == "PENDING"


def test_delete_refuses_while_a_job_is_running(server):
    team = "team_test"
    team_dir = server.SUBMISSIONS_DIR / team / "weights"
    team_dir.mkdir(parents=True)
    server.upsert_submission(submission_payload(server, team))
    with server._jobs_lock:
        server._jobs[team] = "evaluate"
    try:
        with pytest.raises(server.ApiError) as error:
            server.delete_submission(team)
        assert error.value.status == 409
        assert (server.SUBMISSIONS_DIR / team).exists()
    finally:
        with server._jobs_lock:
            server._jobs.pop(team, None)


def test_start_job_refuses_a_submission_that_does_not_exist(server):
    assert server.start_job("missing") is False
    assert "missing" not in server._jobs


def test_colab_available_reports_a_missing_cli(server, monkeypatch):
    monkeypatch.setattr(server.shutil, "which", lambda name: None)
    assert "Colab CLI" in server.colab_available_error()


def test_colab_available_rejects_uncommitted_server_code(server, monkeypatch):
    monkeypatch.setattr(server.shutil, "which", lambda name: "/usr/bin/colab")
    monkeypatch.setattr(
        server,
        "_git",
        lambda *arguments, env=None: subprocess.CompletedProcess(
            arguments, 0, " M web/server.py\n", ""
        ),
    )
    assert "commit server code" in server.colab_available_error()


def test_static_server_never_serves_web_data(server, tmp_path, monkeypatch):
    web_dir = tmp_path / "web"
    data_dir = web_dir / "data"
    data_dir.mkdir(parents=True)
    (web_dir / "index.html").write_text("index", encoding="utf-8")
    (data_dir / "secret.txt").write_text("secret", encoding="utf-8")
    monkeypatch.setattr(server, "WEB_DIR", web_dir)
    monkeypatch.setattr(server, "DATA_DIR", data_dir)

    class StubHandler:
        def __init__(self):
            self.statuses = []
            self.wfile = io.BytesIO()

        def send_error(self, code, message=None):
            self.statuses.append(code)

        def send_response(self, code):
            self.statuses.append(code)

        def send_header(self, key, value):
            return None

        def end_headers(self):
            return None

    blocked = StubHandler()
    server.serve_static(blocked, "/data/secret.txt")
    assert blocked.statuses == [404]
    assert blocked.wfile.getvalue() == b""

    allowed = StubHandler()
    server.serve_static(allowed, "/index.html")
    assert allowed.statuses == [200]
    assert allowed.wfile.getvalue() == b"index"


def test_recovery_requeues_a_row_whose_owner_died(server, monkeypatch):
    server.upsert_submission({**submission_payload(server, "team_test"), "status": "RUNNING"})
    started = []
    monkeypatch.setattr(server, "start_job", lambda team: started.append(team) or True)

    teams = server.recover_interrupted_jobs(requeue=False)

    assert teams == ["team_test"]
    assert started == []
    submission = server.read_submission("team_test")
    assert submission["status"] == "PENDING"
    assert "restarted" in submission["detail"]
    assert submission["attempts"] == 0


def test_recovery_dispatches_requeued_teams_when_asked(server, monkeypatch):
    server.upsert_submission({**submission_payload(server, "team_test"), "status": "RUNNING"})
    started = []
    monkeypatch.setattr(server, "start_job", lambda team: started.append(team) or True)

    assert server.recover_interrupted_jobs() == ["team_test"]
    assert started == ["team_test"]


def test_recovery_leaves_jobs_owned_by_a_live_process(server):
    server.upsert_submission(submission_payload(server, "team_test"))
    server.set_status("team_test", "RUNNING", "Colab evaluation running", owner=True)

    teams = server.recover_interrupted_jobs(requeue=False)

    assert teams == []
    assert server.read_submission("team_test")["status"] == "RUNNING"


def test_recovery_records_an_error_once_the_budget_is_spent(server):
    server.upsert_submission(submission_payload(server, "team_test"))
    server.set_status("team_test", "RUNNING", "running", attempt=server.MAX_COLAB_ATTEMPTS)

    teams = server.recover_interrupted_jobs(requeue=False)

    assert teams == []
    submission = server.read_submission("team_test")
    assert submission["status"] == "ERROR"
    assert "re-check manually" in submission["detail"]


def test_recovery_heals_a_legacy_restart_row_and_ignores_fresh_pending(server):
    server.upsert_submission(submission_payload(server, "fresh_team"))
    server.upsert_submission(submission_payload(server, "legacy_team"))
    server.set_status("legacy_team", "PENDING", server.RESTART_DETAIL)

    teams = server.recover_interrupted_jobs(requeue=False)

    assert teams == ["legacy_team"]
    assert server.read_submission("fresh_team")["status"] == "PENDING"


def test_colab_job_retries_transient_failures_then_succeeds(server, monkeypatch):
    team = "team_test"
    server.upsert_submission(submission_payload(server, team))
    monkeypatch.setattr(server, "MAX_COLAB_ATTEMPTS", 3)
    monkeypatch.setattr(server, "RETRY_DELAY_SEC", 0)
    monkeypatch.setattr(server, "sync_submission_ref", lambda _team: ("c" * 40, "branch"))
    monkeypatch.setattr(
        server,
        "_git",
        lambda *arguments, env=None: subprocess.CompletedProcess(arguments, 0, "", ""),
    )
    runs = {"count": 0}

    def fake_run(team_id, commit, branch):
        runs["count"] += 1
        if runs["count"] < 3:
            raise RuntimeError("the Colab run produced no results archive: boom")
        source = server.RESULTS_DIR / "colab-src"
        (source / "runs" / team).mkdir(parents=True, exist_ok=True)
        (source / "runs" / team / "result.json").write_text(
            json.dumps(result_payload(team)), encoding="utf-8"
        )
        return source, Path("unused.log")

    monkeypatch.setattr(server, "run_colab_for_team", fake_run)

    server.run_colab_job(team)

    assert runs["count"] == 3
    submission = server.read_submission(team)
    assert submission["status"] == "SUCCESS"
    assert submission["attempts"] == 3
    assert "Colab evaluation finished" in submission["detail"]


def test_colab_job_records_an_error_after_exhausting_attempts(server, monkeypatch):
    team = "team_test"
    server.upsert_submission(submission_payload(server, team))
    monkeypatch.setattr(server, "MAX_COLAB_ATTEMPTS", 2)
    monkeypatch.setattr(server, "RETRY_DELAY_SEC", 0)
    monkeypatch.setattr(server, "sync_submission_ref", lambda _team: ("c" * 40, "branch"))
    monkeypatch.setattr(
        server,
        "_git",
        lambda *arguments, env=None: subprocess.CompletedProcess(arguments, 0, "", ""),
    )
    runs = {"count": 0}

    def fake_run(_team, _commit, _branch):
        runs["count"] += 1
        raise RuntimeError("the Colab run produced no results archive: boom")

    monkeypatch.setattr(server, "run_colab_for_team", fake_run)

    server.run_colab_job(team)

    assert runs["count"] == 2
    submission = server.read_submission(team)
    assert submission["status"] == "ERROR"
    assert submission["attempts"] == 2
    assert "no results archive" in submission["detail"]


def test_upsert_result_keeps_a_recorded_detail_when_the_file_has_none(server):
    team = "team_test"
    server.upsert_submission(submission_payload(server, team))
    server.set_status(team, "SUCCESS", "Colab evaluation finished")

    server.upsert_result(team, result_payload(team))

    assert server.read_submission(team)["detail"] == "Colab evaluation finished"


def test_submission_reports_attempts_and_elapsed(server):
    server.upsert_submission(submission_payload(server, "team_test"))
    server.set_status("team_test", "RUNNING", "running", owner=True, attempt=2)

    submission = server.read_submission("team_test")

    assert submission["attempts"] == 2
    assert submission["job_owner"] == server.INSTANCE_TOKEN
    assert submission["elapsed_sec"] is not None
    assert submission["elapsed_sec"] >= 0


def test_job_log_payload_strips_ansi_and_reports_progress(server):
    jobs = server.DATA_DIR / "jobs"
    jobs.mkdir(parents=True)
    (jobs / "team_test-colab-20260101T000000Z.log").write_text(
        "== full holdout baseline\n"
        "\x1b[31m[stage] MMLU retention and warm-up\x1b[0m\n"
        "[progress] MMLU 5/30 examples\n",
        encoding="utf-8",
    )
    payload = server.job_log_payload("team_test", "RUNNING")
    assert payload["stage"] == "MMLU 5/30 examples"
    assert payload["lines"][-1] == "[progress] MMLU 5/30 examples"
    assert all("\x1b" not in line for line in payload["lines"])
    assert payload["active"] is True
    assert payload["log"] == "team_test-colab-20260101T000000Z.log"


def test_job_log_payload_falls_back_to_the_section_and_status(server):
    jobs = server.DATA_DIR / "jobs"
    jobs.mkdir(parents=True)
    (jobs / "team_test-colab-20260101T000000Z.log").write_text(
        "== full holdout baseline\n== evaluating team_test\n", encoding="utf-8"
    )
    assert server.job_log_payload("team_test", "RUNNING")["stage"] == "Running the submitted model"
    assert server.job_log_payload("team_test", "SUCCESS")["stage"] == "Completed"
    assert server.job_log_payload("missing", "QUEUED")["stage"] == "Queued for Colab"


def test_job_log_payload_prefers_the_latest_section(server):
    jobs = server.DATA_DIR / "jobs"
    jobs.mkdir(parents=True)
    (jobs / "team_test-colab-20260101T000000Z.log").write_text(
        "== evaluating team_test\n[progress] MMLU 30/30 examples\n== leaderboard\n",
        encoding="utf-8",
    )
    assert server.job_log_payload("team_test", "RUNNING")["stage"] == "Writing the leaderboard"
