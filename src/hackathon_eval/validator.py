"""Pre-flight validation: schema, path safety, untrusted code, parameter audit, fingerprint.

SPEC.md §4.1. Every check fails with a distinct machine-readable reason, and a failed validation
writes a ``FAILED_VALIDATION`` result JSON instead of raising so a batch run keeps going.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any, Protocol

from pydantic import ValidationError
from safetensors import safe_open

from .config import (
    PINNED_REVISION_PATTERN,
    ChallengeConfig,
    ConfigError,
    SubmissionManifest,
    SubmissionType,
    format_validation_error,
    load_submission,
    normalise_model_ref,
)
from .scoring import CheckOutcome, failed_result_payload, write_json

SYSTEM_PROMPT_MAX_CHARS = 512

CHECK_SCHEMA = "schema_and_path"
CHECK_UNTRUSTED_CODE = "untrusted_code"
CHECK_PARAMETERS = "parameter_count"
CHECK_SYSTEM_PROMPT = "system_prompt"
CHECK_FINGERPRINT = "fingerprint"

_HF_REPO_PATTERN = re.compile(r"^[A-Za-z0-9][\w.-]*/[\w.-]+$")


class Reason(StrEnum):
    """Machine-readable failure reasons; one per distinct rejection in SPEC.md §4.1."""

    SCHEMA_INVALID = "SCHEMA_INVALID"
    PATH_TRAVERSAL = "PATH_TRAVERSAL"
    PATH_ABSOLUTE = "PATH_ABSOLUTE"
    PATH_OUTSIDE_SUBMISSION_DIR = "PATH_OUTSIDE_SUBMISSION_DIR"
    MODEL_PATH_NOT_FOUND = "MODEL_PATH_NOT_FOUND"
    REVISION_NOT_PINNED = "REVISION_NOT_PINNED"
    CONFIG_MISSING = "CONFIG_MISSING"
    CONFIG_UNREADABLE = "CONFIG_UNREADABLE"
    AUTO_MAP_PRESENT = "AUTO_MAP_PRESENT"
    TRUST_REMOTE_CODE_REQUIRED = "TRUST_REMOTE_CODE_REQUIRED"
    REMOTE_FETCH_FAILED = "REMOTE_FETCH_FAILED"
    QUANTIZED_WEIGHTS = "QUANTIZED_WEIGHTS"
    MODEL_FAMILY_MISMATCH = "MODEL_FAMILY_MISMATCH"
    MISSING_SAFETENSORS = "MISSING_SAFETENSORS"
    MISSING_ADAPTER_CONFIG = "MISSING_ADAPTER_CONFIG"
    MISSING_ADAPTER_WEIGHTS = "MISSING_ADAPTER_WEIGHTS"
    BASE_MODEL_MISMATCH = "BASE_MODEL_MISMATCH"
    PARAMETER_COUNT_UNKNOWN = "PARAMETER_COUNT_UNKNOWN"
    PARAMETER_LIMIT_EXCEEDED = "PARAMETER_LIMIT_EXCEEDED"
    SAFETENSORS_UNREADABLE = "SAFETENSORS_UNREADABLE"
    SYSTEM_PROMPT_TOO_LONG = "SYSTEM_PROMPT_TOO_LONG"


class RemoteError(RuntimeError):
    """A Hugging Face repo, revision or file could not be read."""


class RemoteSource(Protocol):
    """The Hugging Face surface the validator needs; faked wholesale in tests."""

    def fetch_text(self, repo: str, filename: str, revision: str | None) -> str: ...

    def total_parameters(self, repo: str, revision: str | None) -> int | None: ...

    def list_files(self, repo: str, revision: str | None) -> Sequence[tuple[str, int]]: ...


class HuggingFaceRemote:
    """Production resolver. Imports ``huggingface_hub`` lazily so unit tests need no network."""

    def __init__(self) -> None:
        self._api: Any = None

    @property
    def api(self) -> Any:
        if self._api is None:
            from huggingface_hub import HfApi

            self._api = HfApi()
        return self._api

    def fetch_text(self, repo: str, filename: str, revision: str | None) -> str:
        from huggingface_hub import hf_hub_download

        try:
            local = hf_hub_download(repo_id=repo, filename=filename, revision=revision)
        except Exception as exc:  # noqa: BLE001 - surfaced as a validation reason
            raise RemoteError(
                f"{repo}@{revision or 'default'}: cannot fetch {filename}: {exc}"
            ) from exc
        return Path(local).read_text(encoding="utf-8")

    def total_parameters(self, repo: str, revision: str | None) -> int | None:
        try:
            info = self.api.model_info(repo_id=repo, revision=revision)
        except Exception as exc:  # noqa: BLE001 - surfaced as a validation reason
            raise RemoteError(f"{repo}@{revision or 'default'}: {exc}") from exc
        safetensors = getattr(info, "safetensors", None)
        if not safetensors:
            return None
        if isinstance(safetensors, dict):
            total = safetensors.get("total")
            if total is None:
                total = sum(int(value) for value in (safetensors.get("parameters") or {}).values())
        else:
            total = getattr(safetensors, "total", None)
        return int(total) if total is not None else None

    def list_files(self, repo: str, revision: str | None) -> Sequence[tuple[str, int]]:
        try:
            info = self.api.model_info(repo_id=repo, revision=revision, files_metadata=True)
        except Exception as exc:  # noqa: BLE001 - surfaced as a validation reason
            raise RemoteError(f"{repo}@{revision or 'default'}: {exc}") from exc
        return [(sibling.rfilename, int(sibling.size or 0)) for sibling in (info.siblings or [])]


@dataclass(frozen=True)
class ModelSource:
    kind: str
    path: Path | None = None
    repo: str | None = None
    revision: str | None = None

    @property
    def ref(self) -> str:
        if self.kind == "local":
            assert self.path is not None
            return str(self.path)
        assert self.repo is not None
        return self.repo


@dataclass
class Evidence:
    config_filename: str | None = None
    config_bytes: bytes | None = None
    tensors: list[tuple[str, int]] | None = None

    def merge(self, other: Evidence | None) -> None:
        if other is None:
            return
        for attribute in ("config_filename", "config_bytes", "tensors"):
            value = getattr(other, attribute)
            if value is not None:
                setattr(self, attribute, value)


@dataclass(frozen=True)
class ValidationResult:
    team_id: str
    manifest_path: Path
    passed: bool
    checks: list[CheckOutcome]
    fingerprint: str | None = None
    manifest: SubmissionManifest | None = None
    model_ref: str | None = None
    adapter_ref: str | None = None

    @property
    def failures(self) -> list[CheckOutcome]:
        return [check for check in self.checks if check.passed is False]

    @property
    def primary_reason(self) -> str | None:
        failures = self.failures
        return failures[0].reason if failures else None

    def summary(self) -> str:
        if self.passed:
            return f"{self.team_id}: validation passed ({self.fingerprint})"
        lines = [f"{self.team_id}: validation FAILED"]
        for failure in self.failures:
            lines.append(f"  {failure.name}: {failure.reason} - {failure.detail or ''}".rstrip())
        return "\n".join(lines)


def sum_safetensors_parameters(paths: Iterable[Path]) -> int:
    """Sum tensor shapes from the safetensors headers without reading any tensor data."""
    total = 0
    for path in paths:
        try:
            with safe_open(str(path), framework="np") as handle:
                for name in handle.keys():
                    total += math.prod(handle.get_slice(name).get_shape())
        except Exception as exc:  # noqa: BLE001 - surfaced as a validation reason
            raise ValueError(f"{path}: {exc}") from exc
    return total


def _looks_like_explicit_path(value: str) -> bool:
    return value.startswith(("./", "../", "/", "~")) or value in (".", "..")


def _safetensors_in(model_dir: Path) -> list[Path]:
    return sorted(model_dir.glob("*.safetensors"))


def _adapter_weights_in(model_dir: Path) -> list[Path]:
    return sorted(model_dir.glob("adapter_model*.safetensors"))


def _is_blank(value: str | None) -> bool:
    return value is None or not value.strip()


def _resolve_source(
    manifest: SubmissionManifest, submission_dir: Path
) -> tuple[ModelSource | None, tuple[Reason, str] | None]:
    raw = manifest.model_source.strip()
    local_candidate = submission_dir / raw
    treat_as_path = _looks_like_explicit_path(raw)
    if not treat_as_path:
        try:
            treat_as_path = local_candidate.exists()
        except OSError:
            treat_as_path = False
    if not treat_as_path and _HF_REPO_PATTERN.fullmatch(raw):
        revision = (manifest.revision or "").strip().lower()
        if not PINNED_REVISION_PATTERN.fullmatch(revision):
            return None, (
                Reason.REVISION_NOT_PINNED,
                (
                    "Hugging Face sources must pin an immutable commit SHA in 'revision' "
                    f"(got {manifest.revision!r}); branch names such as 'main' are rejected"
                ),
            )
        return ModelSource(kind="remote", repo=raw, revision=revision), None

    if ".." in Path(raw).parts:
        return None, (Reason.PATH_TRAVERSAL, f"model_source {raw!r} contains a '..' segment")
    if raw.startswith("~") or Path(raw).is_absolute():
        return None, (
            Reason.PATH_ABSOLUTE,
            f"model_source {raw!r} must be relative to the manifest",
        )
    try:
        resolved = local_candidate.resolve()
    except OSError as exc:
        return None, (Reason.PATH_OUTSIDE_SUBMISSION_DIR, f"{raw!r} cannot be resolved: {exc}")
    if not resolved.is_relative_to(submission_dir):
        return None, (
            Reason.PATH_OUTSIDE_SUBMISSION_DIR,
            f"model_source {raw!r} resolves outside {submission_dir}",
        )
    if not resolved.is_dir():
        return None, (
            Reason.MODEL_PATH_NOT_FOUND,
            f"model_source {raw!r} is not a directory under {submission_dir}",
        )
    return ModelSource(kind="local", path=resolved), None


def _config_object(raw: bytes, origin: str) -> tuple[dict[str, Any] | None, CheckOutcome]:
    try:
        parsed = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        return None, CheckOutcome.failed(
            CHECK_UNTRUSTED_CODE, Reason.CONFIG_UNREADABLE.value, f"{origin}: {exc}"
        )
    if not isinstance(parsed, dict):
        return None, CheckOutcome.failed(
            CHECK_UNTRUSTED_CODE, Reason.CONFIG_UNREADABLE.value, f"{origin}: not a JSON object"
        )
    return parsed, CheckOutcome.ok(CHECK_UNTRUSTED_CODE)


def _scan_config(
    config: dict[str, Any],
    origin: str,
    challenge: ChallengeConfig,
    *,
    check_family: bool,
) -> CheckOutcome:
    if config.get("quantization_config"):
        return CheckOutcome.failed(
            CHECK_UNTRUSTED_CODE,
            Reason.QUANTIZED_WEIGHTS.value,
            f"{origin} declares quantization_config; only full-precision safetensors are accepted",
        )
    if "auto_map" in config:
        return CheckOutcome.failed(
            CHECK_UNTRUSTED_CODE,
            Reason.AUTO_MAP_PRESENT.value,
            f"{origin} declares auto_map, which requires executing participant code",
        )
    if config.get("trust_remote_code") is True:
        return CheckOutcome.failed(
            CHECK_UNTRUSTED_CODE,
            Reason.TRUST_REMOTE_CODE_REQUIRED.value,
            f"{origin} sets trust_remote_code=true",
        )
    if check_family:
        expected_type = challenge.challenge.base_model_type
        if expected_type and config.get("model_type") != expected_type:
            return CheckOutcome.failed(
                CHECK_UNTRUSTED_CODE,
                Reason.MODEL_FAMILY_MISMATCH.value,
                f"{origin} declares model_type={config.get('model_type')!r}; "
                f"the fixed base model is {expected_type!r}",
            )
        architectures = config.get("architectures") or []
        missing = [
            name for name in challenge.challenge.base_architectures if name not in architectures
        ]
        if missing:
            return CheckOutcome.failed(
                CHECK_UNTRUSTED_CODE,
                Reason.MODEL_FAMILY_MISMATCH.value,
                f"{origin} architectures={architectures!r}; missing {missing!r}",
            )
    return CheckOutcome.ok(CHECK_UNTRUSTED_CODE)


def _check_untrusted_code(
    manifest: SubmissionManifest,
    source: ModelSource,
    challenge: ChallengeConfig,
    remote: RemoteSource,
) -> tuple[CheckOutcome, Evidence]:
    evidence = Evidence()
    if manifest.submission_type is SubmissionType.lora_adapter:
        if source.kind == "remote":
            return CheckOutcome.ok(
                CHECK_UNTRUSTED_CODE, "adapter repo: base model config is organizer-owned"
            ), evidence
        config_path = source.path / "config.json"  # type: ignore[operator]
        if not config_path.is_file():
            return CheckOutcome.ok(
                CHECK_UNTRUSTED_CODE, "adapter directory has no config.json"
            ), evidence
        raw = config_path.read_bytes()
        evidence.config_filename, evidence.config_bytes = "config.json", raw
        config, outcome = _config_object(raw, str(config_path))
        if config is None:
            return outcome, evidence
        return _scan_config(
            config, str(config_path), challenge, check_family=False
        ), evidence

    if source.kind == "local":
        config_path = source.path / "config.json"  # type: ignore[operator]
        if not config_path.is_file():
            return (
                CheckOutcome.failed(
                    CHECK_UNTRUSTED_CODE,
                    Reason.CONFIG_MISSING.value,
                    f"{config_path} does not exist; a servable checkpoint needs config.json",
                ),
                evidence,
            )
        raw = config_path.read_bytes()
        evidence.config_filename, evidence.config_bytes = "config.json", raw
        config, outcome = _config_object(raw, str(config_path))
        if config is None:
            return outcome, evidence
        return _scan_config(
            config, str(config_path), challenge, check_family=True
        ), evidence

    assert source.repo is not None
    try:
        text = remote.fetch_text(source.repo, "config.json", source.revision)
    except RemoteError as exc:
        return CheckOutcome.failed(
            CHECK_UNTRUSTED_CODE, Reason.REMOTE_FETCH_FAILED.value, str(exc)
        ), evidence
    raw = text.encode("utf-8")
    evidence.config_filename, evidence.config_bytes = "config.json", raw
    config, outcome = _config_object(raw, f"{source.repo}@config.json")
    if config is None:
        return outcome, evidence
    return _scan_config(
        config, f"{source.repo}@config.json", challenge, check_family=True
    ), evidence


def _check_system_prompt(manifest: SubmissionManifest) -> CheckOutcome:
    prompt = manifest.system_prompt
    if _is_blank(prompt):
        return CheckOutcome.ok(CHECK_SYSTEM_PROMPT, "no system prompt")
    assert prompt is not None
    if len(prompt) > SYSTEM_PROMPT_MAX_CHARS:
        return CheckOutcome.failed(
            CHECK_SYSTEM_PROMPT,
            Reason.SYSTEM_PROMPT_TOO_LONG.value,
            f"{len(prompt)} characters exceeds the {SYSTEM_PROMPT_MAX_CHARS}-character cap",
        )
    return CheckOutcome.ok(CHECK_SYSTEM_PROMPT, f"{len(prompt)} characters")


def _limit_failure(total: int, limit: int) -> CheckOutcome:
    return CheckOutcome.failed(
        CHECK_PARAMETERS,
        Reason.PARAMETER_LIMIT_EXCEEDED.value,
        f"audited {total:,} parameters, which is at or above max_parameters={limit:,}",
    )


def _check_parameters_merged(
    manifest: SubmissionManifest,
    source: ModelSource,
    challenge: ChallengeConfig,
    remote: RemoteSource,
) -> tuple[CheckOutcome, Evidence]:
    evidence = Evidence()
    limit = challenge.challenge.max_parameters
    if source.kind == "local":
        assert source.path is not None
        files = _safetensors_in(source.path)
        if not files:
            return (
                CheckOutcome.failed(
                    CHECK_PARAMETERS,
                    Reason.MISSING_SAFETENSORS.value,
                    f"no *.safetensors in {source.path}; the parameter count cannot be audited",
                ),
                evidence,
            )
        evidence.tensors = [(file.name, file.stat().st_size) for file in files]
        try:
            total = sum_safetensors_parameters(files)
        except ValueError as exc:
            return (
                CheckOutcome.failed(
                    CHECK_PARAMETERS, Reason.SAFETENSORS_UNREADABLE.value, str(exc)
                ),
                evidence,
            )
    else:
        assert source.repo is not None
        try:
            total = remote.total_parameters(source.repo, source.revision)
            files = remote.list_files(source.repo, source.revision)
        except RemoteError as exc:
            return (
                CheckOutcome.failed(CHECK_PARAMETERS, Reason.REMOTE_FETCH_FAILED.value, str(exc)),
                evidence,
            )
        evidence.tensors = [(name, size) for name, size in files if name.endswith(".safetensors")]
        if total is None:
            return (
                CheckOutcome.failed(
                    CHECK_PARAMETERS,
                    Reason.PARAMETER_COUNT_UNKNOWN.value,
                    f"{source.repo}@{source.revision} publishes no safetensors parameter metadata",
                ),
                evidence,
            )
    if total >= limit:
        return _limit_failure(total, limit), evidence
    return CheckOutcome.ok(CHECK_PARAMETERS, f"{total:,} parameters < {limit:,}"), evidence


def _check_parameters_adapter(
    manifest: SubmissionManifest,
    source: ModelSource,
    challenge: ChallengeConfig,
    remote: RemoteSource,
) -> tuple[CheckOutcome, Evidence, str | None]:
    """Audit base + adapter parameters; the adapter's accepted base ref comes back third."""
    evidence = Evidence()
    limit = challenge.challenge.max_parameters
    allowed = challenge.challenge.allowed_base_model_refs

    if source.kind == "local":
        assert source.path is not None
        adapter_config_path = source.path / "adapter_config.json"
        if not adapter_config_path.is_file():
            return (
                CheckOutcome.failed(
                    CHECK_PARAMETERS,
                    Reason.MISSING_ADAPTER_CONFIG.value,
                    f"{adapter_config_path} does not exist",
                ),
                evidence,
                None,
            )
        raw = adapter_config_path.read_bytes()
        evidence.config_filename, evidence.config_bytes = "adapter_config.json", raw
        try:
            adapter_config = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            return (
                CheckOutcome.failed(
                    CHECK_PARAMETERS,
                    Reason.CONFIG_UNREADABLE.value,
                    f"{adapter_config_path}: {exc}",
                ),
                evidence,
                None,
            )
        files = _adapter_weights_in(source.path)
        evidence.tensors = [(file.name, file.stat().st_size) for file in files]
        if not files:
            return (
                CheckOutcome.failed(
                    CHECK_PARAMETERS,
                    Reason.MISSING_ADAPTER_WEIGHTS.value,
                    f"no adapter_model*.safetensors in {source.path}",
                ),
                evidence,
                None,
            )
        try:
            adapter_params = sum_safetensors_parameters(files)
        except ValueError as exc:
            return (
                CheckOutcome.failed(
                    CHECK_PARAMETERS, Reason.SAFETENSORS_UNREADABLE.value, str(exc)
                ),
                evidence,
                None,
            )
    else:
        assert source.repo is not None
        try:
            raw = remote.fetch_text(source.repo, "adapter_config.json", source.revision).encode(
                "utf-8"
            )
            files = remote.list_files(source.repo, source.revision)
            adapter_params = remote.total_parameters(source.repo, source.revision)
        except RemoteError as exc:
            return (
                CheckOutcome.failed(CHECK_PARAMETERS, Reason.REMOTE_FETCH_FAILED.value, str(exc)),
                evidence,
                None,
            )
        evidence.config_filename, evidence.config_bytes = "adapter_config.json", raw
        evidence.tensors = [
            (name, size)
            for name, size in files
            if name.startswith("adapter_model") and name.endswith(".safetensors")
        ]
        try:
            adapter_config = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            return (
                CheckOutcome.failed(
                    CHECK_PARAMETERS, Reason.CONFIG_UNREADABLE.value, f"{source.repo}: {exc}"
                ),
                evidence,
                None,
            )
        if adapter_params is None:
            return (
                CheckOutcome.failed(
                    CHECK_PARAMETERS,
                    Reason.PARAMETER_COUNT_UNKNOWN.value,
                    f"{source.repo}@{source.revision} publishes no safetensors parameter metadata",
                ),
                evidence,
                None,
            )

    base_ref = adapter_config.get("base_model_name_or_path")
    adapter_base = None if _is_blank(base_ref) else normalise_model_ref(str(base_ref))
    if adapter_base is None or adapter_base not in allowed:
        return (
            CheckOutcome.failed(
                CHECK_PARAMETERS,
                Reason.BASE_MODEL_MISMATCH.value,
                f"adapter base_model_name_or_path={base_ref!r} does not name an accepted base "
                f"model ({', '.join(allowed)})",
            ),
            evidence,
            None,
        )

    try:
        base_params = remote.total_parameters(adapter_base, None)
    except RemoteError as exc:
        return (
            CheckOutcome.failed(CHECK_PARAMETERS, Reason.REMOTE_FETCH_FAILED.value, str(exc)),
            evidence,
            None,
        )
    if base_params is None:
        return (
            CheckOutcome.failed(
                CHECK_PARAMETERS,
                Reason.PARAMETER_COUNT_UNKNOWN.value,
                f"no published parameter count for the base model {adapter_base}",
            ),
            evidence,
            None,
        )
    total = base_params + int(adapter_params)
    if total >= limit:
        return _limit_failure(total, limit), evidence, None
    return (
        CheckOutcome.ok(
            CHECK_PARAMETERS,
            f"{base_params:,} base + {int(adapter_params):,} adapter = {total:,} "
            f"parameters < {limit:,}",
        ),
        evidence,
        adapter_base,
    )


def _fingerprint(
    manifest_bytes: bytes,
    config_filename: str,
    config_bytes: bytes,
    tensors: Sequence[tuple[str, int]],
) -> str:
    digest = hashlib.sha256()
    digest.update(b"hackathon-eval/fingerprint/v1\0")
    digest.update(b"manifest\0")
    digest.update(manifest_bytes)
    digest.update(b"\0config\0")
    digest.update(config_filename.encode("utf-8"))
    digest.update(b"\0")
    digest.update(config_bytes)
    digest.update(b"\0tensors\0")
    for name, size in sorted(tensors):
        digest.update(f"{name}\0{size}\0".encode())
    return "sha256:" + digest.hexdigest()


def validate(
    manifest_path: Path | str,
    challenge: ChallengeConfig,
    *,
    remote: RemoteSource | None = None,
) -> ValidationResult:
    """Run all five checks (SPEC.md §4.1); never raises for a bad submission."""
    remote = remote or HuggingFaceRemote()
    path = Path(manifest_path)
    manifest_bytes = path.read_bytes() if path.is_file() else b""
    team_id = path.parent.name or path.stem or "unknown"

    try:
        manifest = load_submission(path)
    except (ConfigError, ValidationError) as exc:
        detail = format_validation_error(exc) if isinstance(exc, ValidationError) else str(exc)
        return ValidationResult(
            team_id=team_id,
            manifest_path=path,
            passed=False,
            checks=[CheckOutcome.failed(CHECK_SCHEMA, Reason.SCHEMA_INVALID.value, detail)],
            manifest=None,
            model_ref=None,
            adapter_ref=None,
        )

    submission_dir = path.parent.resolve()
    source, failure = _resolve_source(manifest, submission_dir)
    checks: list[CheckOutcome] = []
    if failure is not None:
        reason, detail = failure
        checks.append(CheckOutcome.failed(CHECK_SCHEMA, reason.value, detail))
        return ValidationResult(
            team_id=team_id,
            manifest_path=path,
            passed=False,
            checks=checks,
            manifest=manifest,
            model_ref=None,
            adapter_ref=None,
        )
    assert source is not None
    checks.append(CheckOutcome.ok(CHECK_SCHEMA, source.ref))

    evidence = Evidence()
    untrusted_outcome, untrusted_evidence = _check_untrusted_code(
        manifest, source, challenge, remote
    )
    evidence.merge(untrusted_evidence)
    checks.append(untrusted_outcome)

    adapter_base: str | None = None
    if manifest.submission_type is SubmissionType.lora_adapter:
        parameters_outcome, parameter_evidence, adapter_base = _check_parameters_adapter(
            manifest, source, challenge, remote
        )
    else:
        parameters_outcome, parameter_evidence = _check_parameters_merged(
            manifest, source, challenge, remote
        )
    evidence.merge(parameter_evidence)
    checks.append(parameters_outcome)

    checks.append(_check_system_prompt(manifest))

    fingerprint: str | None = None
    if (
        evidence.config_filename
        and evidence.config_bytes is not None
        and evidence.tensors is not None
    ):
        fingerprint = _fingerprint(
            manifest_bytes, evidence.config_filename, evidence.config_bytes, evidence.tensors
        )
        checks.append(CheckOutcome.ok(CHECK_FINGERPRINT, fingerprint))
    else:
        checks.append(
            CheckOutcome.skipped(CHECK_FINGERPRINT, "config bytes or tensor list unavailable")
        )

    passed = all(check.passed is not False for check in checks)
    adapter_ref = None
    if manifest.submission_type is SubmissionType.lora_adapter:
        adapter_ref = source.ref
        # vLLM must serve the base the adapter was trained against, not just the anchor.
        model_ref = adapter_base or challenge.challenge.base_model
    else:
        model_ref = source.ref
    return ValidationResult(
        team_id=team_id,
        manifest_path=path,
        passed=passed,
        checks=checks,
        fingerprint=fingerprint,
        manifest=manifest,
        model_ref=model_ref,
        adapter_ref=adapter_ref,
    )


def write_failure(
    result: ValidationResult, output_dir: Path | str, *, dtype: str | None = None
) -> Path:
    manifest = result.manifest
    payload = failed_result_payload(
        team_id=result.team_id,
        display_name=manifest.display_name if manifest else None,
        technique=manifest.technique if manifest else None,
        submission_type=manifest.submission_type.value if manifest else None,
        manifest_path=str(result.manifest_path),
        checks=result.checks,
        fingerprint=result.fingerprint,
        dtype=dtype,
    )
    return write_json(Path(output_dir) / "runs" / result.team_id / "result.json", payload)


def validate_and_record(
    manifest_path: Path | str,
    challenge: ChallengeConfig,
    output_dir: Path | str,
    *,
    remote: RemoteSource | None = None,
) -> ValidationResult:
    """Validate; on failure write the ``FAILED_VALIDATION`` record the batch run expects."""
    result = validate(manifest_path, challenge, remote=remote)
    if not result.passed:
        write_failure(result, output_dir, dtype=challenge.vllm.dtype)
    return result
