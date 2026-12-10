"""Pydantic contracts for ``configs/challenge.yaml`` and ``submissions/*/submission.yaml``.

Both files are judging policy. The models below mirror SPEC.md §3.1 and §3.2 key for key and
enforce every bound the spec states, so a malformed config or manifest fails loudly at load time
instead of silently scoring a different challenge.
"""

from __future__ import annotations

import hashlib
import json
import re
from datetime import date
from enum import StrEnum
from pathlib import Path
from typing import Any

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)

PACKAGE_DIR = Path(__file__).resolve().parent

PINNED_REVISION_PATTERN = re.compile(r"^[0-9a-f]{7,40}$")
RELEASE_DATE_PATTERN = re.compile(r"^\d{4}-\d{2}-\d{2}$")
SUPPORTED_DTYPES = ("bfloat16", "float16", "float32")


class ConfigError(ValueError):
    """A file exists but cannot be read as the contract it claims to be."""


class StrictModel(BaseModel):
    """Reject unknown keys: a typo in a judging config must never be silently ignored."""

    model_config = ConfigDict(extra="forbid")


def normalise_model_ref(value: str) -> str:
    """Trim whitespace and a trailing slash so two spellings of one repo id compare equal."""
    return value.strip().rstrip("/")


def default_challenge_config_path() -> Path:
    """``configs/challenge.yaml`` of an editable install, else relative to the current directory."""
    editable = PACKAGE_DIR.parents[1] / "configs" / "challenge.yaml"
    if editable.is_file():
        return editable
    return Path("configs") / "challenge.yaml"


def read_yaml_mapping(path: Path | str) -> dict[str, Any]:
    """Read a YAML file that must contain a mapping at the top level."""
    target = Path(path)
    try:
        text = target.read_text(encoding="utf-8")
    except FileNotFoundError as exc:
        raise ConfigError(f"{target}: file not found") from exc
    except OSError as exc:
        raise ConfigError(f"{target}: cannot be read ({exc.strerror})") from exc
    try:
        document = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise ConfigError(f"{target}: invalid YAML ({exc})") from exc
    if document is None:
        raise ConfigError(f"{target}: file is empty")
    if not isinstance(document, dict):
        raise ConfigError(f"{target}: expected a YAML mapping at the top level")
    return document


def format_validation_error(exc: ValidationError) -> str:
    """Flatten a pydantic error into the ``field: message; field: message`` form used everywhere."""
    parts = []
    for error in exc.errors():
        location = ".".join(str(part) for part in error["loc"]) or "<root>"
        parts.append(f"{location}: {error['msg']}")
    return "; ".join(parts)


class SubmissionType(StrEnum):
    merged_hf = "merged_hf"
    local_weights = "local_weights"
    lora_adapter = "lora_adapter"


class ChallengeMeta(StrictModel):
    """The challenge rules: the baseline anchor plus every accepted fine-tune source.

    ``base_model`` is the untouched model the baseline, efficiency and retention comparisons are
    anchored to. ``allowed_base_models`` is what a submission may be fine-tuned from; when omitted
    it defaults to the anchor alone, and it must always include the anchor.
    """

    name: str
    base_model: str
    allowed_base_models: list[str] | None = None
    base_model_type: str = "qwen3"
    base_architectures: list[str] = Field(default_factory=lambda: ["Qwen3ForCausalLM"])
    max_parameters: int = Field(gt=0)
    allow_trust_remote_code: bool

    @field_validator("base_model")
    @classmethod
    def _base_model_not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("challenge.base_model must not be blank")
        return value

    @field_validator("allowed_base_models")
    @classmethod
    def _allowed_entries_not_blank(cls, value: list[str] | None) -> list[str] | None:
        if value is None:
            return None
        if any(not ref.strip() for ref in value):
            raise ValueError("challenge.allowed_base_models must not contain a blank entry")
        return value

    @model_validator(mode="after")
    def _allowed_base_models_are_consistent(self) -> ChallengeMeta:
        if self.allowed_base_models is None:
            self.allowed_base_models = [self.base_model]
        refs = [normalise_model_ref(ref) for ref in self.allowed_base_models]
        if len(set(refs)) != len(refs):
            raise ValueError("challenge.allowed_base_models must not repeat a model")
        if normalise_model_ref(self.base_model) not in refs:
            raise ValueError(
                "challenge.allowed_base_models must include challenge.base_model: the baseline "
                "anchor is itself an accepted fine-tune source"
            )
        return self

    @property
    def allowed_base_model_refs(self) -> tuple[str, ...]:
        """The accepted fine-tune sources, normalised for comparison."""
        assert self.allowed_base_models is not None  # the model validator guarantees this
        return tuple(normalise_model_ref(ref) for ref in self.allowed_base_models)

    @field_validator("allow_trust_remote_code")
    @classmethod
    def _never_trust_remote_code(cls, value: bool) -> bool:
        if value:
            raise ValueError(
                "challenge.allow_trust_remote_code is a security invariant: the harness never "
                "executes participant code, so this must stay false"
            )
        return value


class VLLMSettings(StrictModel):
    host: str
    port: int = Field(ge=1, le=65535)
    max_model_len: int = Field(gt=0)
    gpu_memory_utilization: float = Field(gt=0, le=1)
    dtype: str
    startup_timeout_sec: int = Field(gt=0)
    request_timeout_sec: int = Field(gt=0)
    enable_reasoning_parser: bool

    @field_validator("dtype")
    @classmethod
    def _supported_dtype(cls, value: str) -> str:
        if value not in SUPPORTED_DTYPES:
            raise ValueError(f"vllm.dtype must be one of {', '.join(SUPPORTED_DTYPES)}")
        return value


class DecodingSettings(StrictModel):
    max_tokens: int = Field(gt=0)
    temperature: float = Field(ge=0, le=2)
    top_p: float = Field(gt=0, le=1)
    seed: int


class LiveBenchSettings(StrictModel):
    enabled: bool
    release_date: str
    categories: list[str]
    max_connections: int = Field(ge=1)
    holdout_ids_path: str | None = None
    # Hub revision per category dataset. Pinned revisions are what makes the split frozen:
    # a rotation upstream changes nothing for a split prepared at a pinned revision.
    revisions: dict[str, str] = Field(default_factory=dict)

    @field_validator("release_date", mode="before")
    @classmethod
    def _plain_date(cls, value: Any) -> Any:
        if isinstance(value, date):
            return value.isoformat()
        return value

    @field_validator("release_date")
    @classmethod
    def _release_date_shape(cls, value: str) -> str:
        if not RELEASE_DATE_PATTERN.fullmatch(value):
            raise ValueError(
                "benchmarks.livebench.release_date must be an ISO date, e.g. 2024-11-25"
            )
        return value

    @field_validator("categories")
    @classmethod
    def _categories(cls, value: list[str]) -> list[str]:
        if not value:
            raise ValueError("benchmarks.livebench.categories must name at least one category")
        if len(set(value)) != len(value):
            raise ValueError("benchmarks.livebench.categories must not repeat a category")
        return value

    @field_validator("revisions")
    @classmethod
    def _revisions(cls, value: dict[str, str]) -> dict[str, str]:
        for category, revision in value.items():
            if not PINNED_REVISION_PATTERN.fullmatch(revision):
                raise ValueError(
                    f"benchmarks.livebench.revisions.{category}: {revision!r} is not a "
                    "7-40 hex character Hub revision"
                )
        return value


class SanityMMLUSettings(StrictModel):
    dataset: str
    subset: str
    split: str
    sample_size: int = Field(gt=0)
    seed: int
    warmup_requests: int = Field(ge=0)
    revision: str | None = None
    holdout_ids_path: str | None = None


class PrivateHoldoutSettings(StrictModel):
    enabled: bool
    path: str


class BenchmarksSettings(StrictModel):
    livebench: LiveBenchSettings
    sanity_mmlu: SanityMMLUSettings
    private_holdout: PrivateHoldoutSettings


class ScoringWeights(StrictModel):
    livebench: float = Field(ge=0, le=1)
    format_compliance: float = Field(ge=0, le=1)
    general_retention: float = Field(ge=0, le=1)
    inference_efficiency: float = Field(ge=0, le=1)


class ScoringSettings(StrictModel):
    weights: ScoringWeights
    private_holdout_weight: float = Field(ge=0, le=1)
    efficiency_cap_ratio: float = Field(gt=0)
    retention_catastrophic_floor: float = Field(ge=0, le=1)

    @model_validator(mode="after")
    def _weights_are_consistent(self) -> ScoringSettings:
        total = sum(self.weights.model_dump().values())
        if abs(total - 1.0) > 1e-9:
            raise ValueError(f"scoring.weights must sum to 1.0 (got {total!r})")
        if self.private_holdout_weight > self.weights.livebench:
            raise ValueError(
                "scoring.private_holdout_weight cannot exceed the livebench weight it "
                "is carved out of"
            )
        return self


class DataArtifactSettings(StrictModel):
    """The published frozen split on the Hugging Face Hub: the artifact every consumer loads.

    ``tag`` names the Hub refs (both repositories carry the same tag) that pin the split. The
    judge downloads this artifact instead of regenerating the split, so scoring inputs stop
    depending on when a machine was provisioned.
    """

    train_repo: str
    holdout_repo: str
    tag: str

    @field_validator("train_repo", "holdout_repo")
    @classmethod
    def _repo_shape(cls, value: str) -> str:
        if not re.fullmatch(r"[\w.-]+/[\w.-]+", value.strip()):
            raise ValueError("must be an org/user and repository name, e.g. org/split-train")
        return value.strip()

    @field_validator("holdout_repo")
    @classmethod
    def _repos_differ(cls, value: str, info: Any) -> str:
        train = (info.data.get("train_repo") or "").strip()
        if train and value.strip() == train:
            raise ValueError("train and holdout repositories must differ")
        return value.strip()


class ChallengeConfig(StrictModel):
    """The single source of truth for rules, base models, weights and limits (SPEC.md §3.1)."""

    challenge: ChallengeMeta
    vllm: VLLMSettings
    decoding: DecodingSettings
    benchmarks: BenchmarksSettings
    scoring: ScoringSettings
    data_artifact: DataArtifactSettings | None = None

    @classmethod
    def load(cls, path: Path | str | None = None) -> ChallengeConfig:
        target = Path(path) if path is not None else default_challenge_config_path()
        try:
            return cls.model_validate(read_yaml_mapping(target))
        except ValidationError as exc:
            raise ConfigError(f"{target}: {format_validation_error(exc)}") from exc

    def fingerprint(self) -> str:
        canonical = json.dumps(self.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
        return "sha256:" + hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class SubmissionManifest(StrictModel):
    """A participant's manifest (SPEC.md §3.2); the only file they submit beside the weights."""

    display_name: str
    technique: str
    submission_type: SubmissionType
    model_source: str
    revision: str | None = None
    system_prompt: str | None = None
    notes: str | None = None

    @field_validator("display_name", "technique", "model_source")
    @classmethod
    def _not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("must not be blank")
        return value


def load_challenge(path: Path | str | None = None) -> ChallengeConfig:
    return ChallengeConfig.load(path)


def load_submission(path: Path | str) -> SubmissionManifest:
    return SubmissionManifest.model_validate(read_yaml_mapping(Path(path)))
