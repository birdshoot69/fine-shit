"""Phase 1 gate: every anti-cheat rejection in SPEC.md §4.1, with distinct reasons."""

from __future__ import annotations

import json

import pytest

from hackathon_eval import validator
from hackathon_eval.config import ChallengeConfig
from hackathon_eval.scoring import CheckOutcome
from hackathon_eval.validator import Reason, validate, validate_and_record
from support import (
    BASE_MODEL,
    BASE_PARAMS,
    PRETRAINED_BASE_MODEL,
    FakeRemote,
    challenge_dict,
    remote_for_adapter,
    write_adapter_dir,
    write_manifest,
    write_model_dir,
    write_safetensors,
)

CHECK_NAMES = [
    "schema_and_path",
    "untrusted_code",
    "parameter_count",
    "system_prompt",
    "fingerprint",
]

QWEN3_CONFIG = {"model_type": "qwen3", "architectures": ["Qwen3ForCausalLM"]}


def challenge(**overrides) -> ChallengeConfig:
    return ChallengeConfig.model_validate(challenge_dict(**overrides))


def reasons(result) -> list[str]:
    return [failure.reason for failure in result.failures]


@pytest.fixture
def valid_local_submission(tmp_path):
    submission_dir = tmp_path / "submissions" / "team_alpha"
    write_model_dir(submission_dir / "weights", shapes={"embed": (4, 4), "head": (2, 3)})
    manifest = write_manifest(submission_dir / "submission.yaml")
    return manifest


def test_valid_local_submission_passes(valid_local_submission):
    result = validate(valid_local_submission, challenge())
    assert result.passed, result.summary()
    assert [check.name for check in result.checks] == CHECK_NAMES
    assert result.fingerprint is not None
    assert result.fingerprint.startswith("sha256:")
    assert len(result.fingerprint) == len("sha256:") + 64
    assert result.model_ref is not None and result.model_ref.endswith("weights")
    assert result.adapter_ref is None
    assert all(check.passed for check in result.checks)


def test_valid_merged_hf_submission_passes(tmp_path):
    repo, revision = "alice/qwen3-0.6b-sft", "a1b2c3d4e5f6"
    remote = FakeRemote(
        texts={(repo, "config.json"): json.dumps(QWEN3_CONFIG)},
        parameters={repo: 596_049_920},
        files={repo: [("config.json", 900), ("model.safetensors", 1_192_099_840)]},
    )
    manifest = write_manifest(
        tmp_path / "submissions" / "team_alpha" / "submission.yaml",
        submission_type="merged_hf",
        model_source=repo,
        revision=revision,
    )
    result = validate(manifest, challenge(), remote=remote)
    assert result.passed, result.summary()
    assert result.model_ref == repo
    assert result.fingerprint is not None


def test_valid_lora_adapter_passes(tmp_path):
    submission_dir = tmp_path / "submissions" / "team_alpha"
    write_adapter_dir(submission_dir / "adapter", shapes={"lora_a": (16, 64), "lora_b": (64, 16)})
    manifest = write_manifest(
        submission_dir / "submission.yaml",
        submission_type="lora_adapter",
        model_source="adapter",
    )
    result = validate(manifest, challenge(), remote=remote_for_adapter())
    assert result.passed, result.summary()
    assert result.model_ref == BASE_MODEL
    assert result.adapter_ref is not None and result.adapter_ref.endswith("adapter")


def test_valid_lora_adapter_from_hf_passes(tmp_path):
    manifest = write_manifest(
        tmp_path / "submissions" / "team_alpha" / "submission.yaml",
        submission_type="lora_adapter",
        model_source="alice/qwen3-0.6b-grpo",
        revision="a1b2c3d4e5f6",
    )
    result = validate(manifest, challenge(), remote=remote_for_adapter())
    assert result.passed, result.summary()
    assert result.model_ref == BASE_MODEL


def test_lora_adapter_on_the_pretrained_base_passes(tmp_path):
    submission_dir = tmp_path / "submissions" / "team_alpha"
    write_adapter_dir(
        submission_dir / "adapter",
        adapter_config={"base_model_name_or_path": PRETRAINED_BASE_MODEL, "r": 16},
    )
    manifest = write_manifest(
        submission_dir / "submission.yaml",
        submission_type="lora_adapter",
        model_source="adapter",
    )
    remote = remote_for_adapter(base_model=PRETRAINED_BASE_MODEL)
    result = validate(manifest, challenge(), remote=remote)
    assert result.passed, result.summary()
    assert result.model_ref == PRETRAINED_BASE_MODEL
    assert result.adapter_ref is not None and result.adapter_ref.endswith("adapter")


def test_lora_adapter_on_the_pretrained_base_from_hf_passes(tmp_path):
    manifest = write_manifest(
        tmp_path / "submissions" / "team_alpha" / "submission.yaml",
        submission_type="lora_adapter",
        model_source="alice/qwen3-0.6b-grpo",
        revision="a1b2c3d4e5f6",
    )
    remote = remote_for_adapter(base_model=PRETRAINED_BASE_MODEL)
    result = validate(manifest, challenge(), remote=remote)
    assert result.passed, result.summary()
    assert result.model_ref == PRETRAINED_BASE_MODEL


def test_lora_adapter_on_an_unlisted_base_is_rejected(tmp_path):
    submission_dir = tmp_path / "submissions" / "team_alpha"
    write_adapter_dir(
        submission_dir / "adapter",
        adapter_config={"base_model_name_or_path": "Qwen/Qwen3-1.7B", "r": 16},
    )
    manifest = write_manifest(
        submission_dir / "submission.yaml",
        submission_type="lora_adapter",
        model_source="adapter",
    )
    result = validate(manifest, challenge(), remote=remote_for_adapter())
    assert not result.passed
    assert Reason.BASE_MODEL_MISMATCH.value in reasons(result)
    assert PRETRAINED_BASE_MODEL in result.failures[0].detail


def test_lora_adapter_on_the_pretrained_base_needs_it_among_the_allowed_models(tmp_path):
    submission_dir = tmp_path / "submissions" / "team_alpha"
    write_adapter_dir(
        submission_dir / "adapter",
        adapter_config={"base_model_name_or_path": PRETRAINED_BASE_MODEL, "r": 16},
    )
    manifest = write_manifest(
        submission_dir / "submission.yaml",
        submission_type="lora_adapter",
        model_source="adapter",
    )
    instruct_only = challenge(challenge__allowed_base_models=[BASE_MODEL])
    result = validate(manifest, instruct_only, remote=remote_for_adapter())
    assert not result.passed
    assert Reason.BASE_MODEL_MISMATCH.value in reasons(result)


@pytest.mark.parametrize("revision", ["main", "master", "HEAD", "v1.0", "abc", "", None])
def test_unpinned_revision_is_rejected(tmp_path, revision):
    manifest = write_manifest(
        tmp_path / "submissions" / "team_alpha" / "submission.yaml",
        submission_type="merged_hf",
        model_source="alice/qwen3-0.6b-sft",
        revision=revision,
    )
    result = validate(manifest, challenge(), remote=FakeRemote())
    assert not result.passed
    assert reasons(result) == [Reason.REVISION_NOT_PINNED.value]


def test_short_commit_sha_is_accepted_as_pinned(tmp_path):
    repo = "alice/qwen3-0.6b-sft"
    remote = FakeRemote(
        texts={(repo, "config.json"): json.dumps(QWEN3_CONFIG)},
        parameters={repo: 596_049_920},
        files={repo: [("model.safetensors", 10)]},
    )
    manifest = write_manifest(
        tmp_path / "submissions" / "team_alpha" / "submission.yaml",
        submission_type="merged_hf",
        model_source=repo,
        revision="a1b2c3d",
    )
    assert validate(manifest, challenge(), remote=remote).passed


def test_auto_map_is_rejected(tmp_path):
    submission_dir = tmp_path / "submissions" / "team_alpha"
    write_model_dir(
        submission_dir / "weights",
        config={"model_type": "custom", "auto_map": {"AutoModel": "model.Custom"}},
    )
    manifest = write_manifest(submission_dir / "submission.yaml")
    result = validate(manifest, challenge())
    assert not result.passed
    assert Reason.AUTO_MAP_PRESENT.value in reasons(result)


def test_trust_remote_code_is_rejected(tmp_path):
    submission_dir = tmp_path / "submissions" / "team_alpha"
    write_model_dir(
        submission_dir / "weights", config={"model_type": "custom", "trust_remote_code": True}
    )
    manifest = write_manifest(submission_dir / "submission.yaml")
    result = validate(manifest, challenge())
    assert not result.passed
    assert Reason.TRUST_REMOTE_CODE_REQUIRED.value in reasons(result)


def test_missing_config_json_is_rejected(tmp_path):
    submission_dir = tmp_path / "submissions" / "team_alpha"
    (submission_dir / "weights").mkdir(parents=True)
    write_safetensors(submission_dir / "weights" / "model.safetensors")
    manifest = write_manifest(submission_dir / "submission.yaml")
    result = validate(manifest, challenge())
    assert not result.passed
    assert Reason.CONFIG_MISSING.value in reasons(result)


def test_checkpoint_at_one_billion_parameters_is_rejected(tmp_path, monkeypatch):
    submission_dir = tmp_path / "submissions" / "team_alpha"
    write_model_dir(submission_dir / "weights")
    manifest = write_manifest(submission_dir / "submission.yaml")

    monkeypatch.setattr(validator, "sum_safetensors_parameters", lambda files: 1_000_000_000)
    result = validate(manifest, challenge())
    assert not result.passed
    assert Reason.PARAMETER_LIMIT_EXCEEDED.value in reasons(result)

    monkeypatch.setattr(validator, "sum_safetensors_parameters", lambda files: 999_999_999)
    assert validate(manifest, challenge()).passed


def test_checkpoint_above_one_billion_parameters_is_rejected(tmp_path, monkeypatch):
    submission_dir = tmp_path / "submissions" / "team_alpha"
    write_model_dir(submission_dir / "weights")
    manifest = write_manifest(submission_dir / "submission.yaml")
    monkeypatch.setattr(validator, "sum_safetensors_parameters", lambda files: 1_238_000_000)
    result = validate(manifest, challenge())
    assert not result.passed
    assert Reason.PARAMETER_LIMIT_EXCEEDED.value in reasons(result)
    assert "1,238,000,000" in result.failures[0].detail


def test_real_safetensors_headers_drive_the_count(tmp_path):
    submission_dir = tmp_path / "submissions" / "team_alpha"
    write_model_dir(submission_dir / "weights", shapes={"a": (10, 10), "b": (5,)})
    manifest = write_manifest(submission_dir / "submission.yaml")

    assert (
        validator.sum_safetensors_parameters([submission_dir / "weights" / "model.safetensors"])
        == 105
    )

    tight = challenge(challenge__max_parameters=100)
    result = validate(manifest, tight)
    assert not result.passed
    assert Reason.PARAMETER_LIMIT_EXCEEDED.value in reasons(result)

    loose = challenge(challenge__max_parameters=105)
    assert not validate(manifest, loose).passed

    roomy = challenge(challenge__max_parameters=106)
    assert validate(manifest, roomy).passed


def test_lora_base_plus_adapter_at_limit_is_rejected(tmp_path):
    submission_dir = tmp_path / "submissions" / "team_alpha"
    write_adapter_dir(submission_dir / "adapter")
    manifest = write_manifest(
        submission_dir / "submission.yaml", submission_type="lora_adapter", model_source="adapter"
    )
    tight = challenge(challenge__max_parameters=BASE_PARAMS + 64)
    result = validate(manifest, tight, remote=remote_for_adapter())
    assert not result.passed
    assert Reason.PARAMETER_LIMIT_EXCEEDED.value in reasons(result)


def test_lora_base_model_mismatch_is_rejected(tmp_path):
    submission_dir = tmp_path / "submissions" / "team_alpha"
    write_adapter_dir(
        submission_dir / "adapter",
        adapter_config={"base_model_name_or_path": "meta-llama/Llama-3.2-1B", "r": 16},
    )
    manifest = write_manifest(
        submission_dir / "submission.yaml", submission_type="lora_adapter", model_source="adapter"
    )
    result = validate(manifest, challenge(), remote=remote_for_adapter())
    assert not result.passed
    assert Reason.BASE_MODEL_MISMATCH.value in reasons(result)


def test_lora_missing_adapter_config_is_rejected(tmp_path):
    submission_dir = tmp_path / "submissions" / "team_alpha"
    write_safetensors(submission_dir / "adapter" / "adapter_model.safetensors")
    manifest = write_manifest(
        submission_dir / "submission.yaml", submission_type="lora_adapter", model_source="adapter"
    )
    result = validate(manifest, challenge(), remote=remote_for_adapter())
    assert not result.passed
    assert Reason.MISSING_ADAPTER_CONFIG.value in reasons(result)


def test_lora_missing_adapter_weights_is_rejected(tmp_path):
    submission_dir = tmp_path / "submissions" / "team_alpha"
    adapter = submission_dir / "adapter"
    adapter.mkdir(parents=True)
    (adapter / "adapter_config.json").write_text(
        json.dumps({"base_model_name_or_path": BASE_MODEL}), encoding="utf-8"
    )
    manifest = write_manifest(
        submission_dir / "submission.yaml", submission_type="lora_adapter", model_source="adapter"
    )
    result = validate(manifest, challenge(), remote=remote_for_adapter())
    assert not result.passed
    assert Reason.MISSING_ADAPTER_WEIGHTS.value in reasons(result)


@pytest.mark.parametrize("source", ["../escape", "weights/../../escape", "./../escape"])
def test_path_traversal_is_rejected(tmp_path, source):
    manifest = write_manifest(
        tmp_path / "submissions" / "team_alpha" / "submission.yaml", model_source=source
    )
    result = validate(manifest, challenge())
    assert not result.passed
    assert Reason.PATH_TRAVERSAL.value in reasons(result)


@pytest.mark.parametrize("source", ["/opt/weights", "~/weights"])
def test_absolute_path_is_rejected(tmp_path, source):
    manifest = write_manifest(
        tmp_path / "submissions" / "team_alpha" / "submission.yaml", model_source=source
    )
    result = validate(manifest, challenge())
    assert not result.passed
    assert Reason.PATH_ABSOLUTE.value in reasons(result)


def test_missing_weights_directory_is_rejected(tmp_path):
    manifest = write_manifest(tmp_path / "submissions" / "team_alpha" / "submission.yaml")
    result = validate(manifest, challenge())
    assert not result.passed
    assert reasons(result) == [Reason.MODEL_PATH_NOT_FOUND.value]
    assert "weights" in result.failures[0].detail


def test_a_merged_checkpoint_from_another_model_family_is_rejected(tmp_path):
    submission_dir = tmp_path / "submissions" / "team_alpha"
    write_model_dir(
        submission_dir / "weights",
        config={"model_type": "llama", "architectures": ["LlamaForCausalLM"]},
    )
    manifest = write_manifest(submission_dir / "submission.yaml")
    result = validate(manifest, challenge())
    assert not result.passed
    assert Reason.MODEL_FAMILY_MISMATCH.value in reasons(result)


def test_quantized_weights_are_rejected(tmp_path):
    submission_dir = tmp_path / "submissions" / "team_alpha"
    write_model_dir(
        submission_dir / "weights",
        config={
            "model_type": "qwen3",
            "architectures": ["Qwen3ForCausalLM"],
            "quantization_config": {"quant_method": "gptq"},
        },
    )
    manifest = write_manifest(submission_dir / "submission.yaml")
    result = validate(manifest, challenge())
    assert not result.passed
    assert Reason.QUANTIZED_WEIGHTS.value in reasons(result)


def test_missing_safetensors_is_rejected(tmp_path):
    submission_dir = tmp_path / "submissions" / "team_alpha"
    (submission_dir / "weights").mkdir(parents=True)
    (submission_dir / "weights" / "config.json").write_text(json.dumps(QWEN3_CONFIG))
    manifest = write_manifest(submission_dir / "submission.yaml")
    result = validate(manifest, challenge())
    assert not result.passed
    assert Reason.MISSING_SAFETENSORS.value in reasons(result)


@pytest.mark.parametrize("length,should_pass", [(512, True), (513, False), (4000, False)])
def test_system_prompt_cap(tmp_path, length, should_pass):
    submission_dir = tmp_path / "submissions" / "team_alpha"
    write_model_dir(submission_dir / "weights")
    manifest = write_manifest(submission_dir / "submission.yaml", system_prompt="x" * length)
    result = validate(manifest, challenge())
    assert result.passed is should_pass
    if not should_pass:
        assert Reason.SYSTEM_PROMPT_TOO_LONG.value in reasons(result)


@pytest.mark.parametrize(
    "overrides",
    [
        {"submission_type": "quantized"},
        {"technique": ""},
        {"team_id": "team_alpha"},
        {"members": ["alice", "bob"]},
        {"unexpected_key": 1},
    ],
)
def test_schema_violations_are_rejected(tmp_path, overrides):
    submission_dir = tmp_path / "submissions" / "team_alpha"
    write_model_dir(submission_dir / "weights")
    manifest = write_manifest(submission_dir / "submission.yaml", **overrides)
    result = validate(manifest, challenge())
    assert not result.passed
    assert Reason.SCHEMA_INVALID.value in reasons(result)


def test_missing_manifest_file_reports_schema_invalid(tmp_path):
    result = validate(tmp_path / "submissions" / "team_alpha" / "submission.yaml", challenge())
    assert not result.passed
    assert reasons(result) == [Reason.SCHEMA_INVALID.value]
    assert "not found" in result.failures[0].detail


def test_remote_fetch_failure_is_reported(tmp_path):
    repo = "alice/qwen3-0.6b-sft"
    remote = FakeRemote(failures={repo: "401 Client Error: repository not found"})
    manifest = write_manifest(
        tmp_path / "submissions" / "team_alpha" / "submission.yaml",
        submission_type="merged_hf",
        model_source=repo,
        revision="a1b2c3d4e5f6",
    )
    result = validate(manifest, challenge(), remote=remote)
    assert not result.passed
    assert Reason.REMOTE_FETCH_FAILED.value in reasons(result)


def test_fingerprint_is_stable_and_content_sensitive(tmp_path):
    submission_dir = tmp_path / "submissions" / "team_alpha"
    write_model_dir(submission_dir / "weights")
    manifest = write_manifest(submission_dir / "submission.yaml")
    first = validate(manifest, challenge())
    second = validate(manifest, challenge())
    assert first.fingerprint == second.fingerprint

    write_manifest(submission_dir / "submission.yaml", notes="a different note")
    third = validate(manifest, challenge())
    assert third.fingerprint != first.fingerprint


def test_failed_validation_writes_result_json_instead_of_raising(tmp_path):
    manifest = write_manifest(tmp_path / "submissions" / "team_alpha" / "submission.yaml")
    output = tmp_path / "results"
    result = validate_and_record(manifest, challenge(), output)
    assert not result.passed

    payload = json.loads((output / "runs" / "team_alpha" / "result.json").read_text())
    assert payload["status"] == "FAILED_VALIDATION"
    assert payload["team_id"] == "team_alpha"
    assert payload["dtype"] == "bfloat16"
    assert payload["error"]["reason"] == Reason.MODEL_PATH_NOT_FOUND.value
    assert payload["error"]["summary"].startswith("MODEL_PATH_NOT_FOUND")
    assert [check["check"] for check in payload["error"]["checks"]] == ["schema_and_path"]


def test_passing_validation_writes_nothing(tmp_path):
    submission_dir = tmp_path / "submissions" / "team_alpha"
    write_model_dir(submission_dir / "weights")
    manifest = write_manifest(submission_dir / "submission.yaml")
    output = tmp_path / "results"
    result = validate_and_record(manifest, challenge(), output)
    assert result.passed
    assert not (output / "runs" / "team_alpha" / "result.json").exists()


def test_system_prompt_accepts_none_blank_and_sized_values(tmp_path):
    submission_dir = tmp_path / "submissions" / "team_alpha"
    write_model_dir(submission_dir / "weights")
    for prompt in (None, "", "You are a careful assistant."):
        manifest = write_manifest(submission_dir / "submission.yaml", system_prompt=prompt)
        assert validate(manifest, challenge()).passed


def test_check_outcome_helpers():
    assert CheckOutcome.ok("x").passed is True
    assert CheckOutcome.failed("x", "R", "d").to_dict() == {
        "check": "x",
        "passed": False,
        "reason": "R",
        "detail": "d",
    }
    assert CheckOutcome.skipped("x", "no prereq").passed is None
