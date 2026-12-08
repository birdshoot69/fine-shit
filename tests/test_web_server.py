"""Tests for the local web backend's manifest, leaderboard, and cleanup paths."""

from __future__ import annotations

import importlib.util
import json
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
