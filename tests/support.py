"""Shared fixtures and builders for the test suite.

Nothing here touches the network, a GPU, or a model download: local checkpoints are written as
real (tiny) safetensors files with numpy, and Hugging Face is replaced by ``FakeRemote``.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from safetensors.numpy import save_file

REPO_ROOT = Path(__file__).resolve().parents[1]

BASE_MODEL = "Qwen/Qwen3-0.6B"
PRETRAINED_BASE_MODEL = "Qwen/Qwen3-0.6B-Base"
BASE_PARAMS = 596_049_920


def challenge_dict(**overrides: Any) -> dict[str, Any]:
    """SPEC.md §3.1, verbatim, as a dict the models accept."""
    document: dict[str, Any] = {
        "challenge": {
            "name": "Sub-1B LLM Fine-Tuning Hackathon",
            "base_model": BASE_MODEL,
            "allowed_base_models": [BASE_MODEL, PRETRAINED_BASE_MODEL],
            "max_parameters": 1000000000,
            "allow_trust_remote_code": False,
        },
        "vllm": {
            "host": "127.0.0.1",
            "port": 8000,
            "max_model_len": 8192,
            "gpu_memory_utilization": 0.85,
            "dtype": "bfloat16",
            "startup_timeout_sec": 180,
            "request_timeout_sec": 120,
            "enable_reasoning_parser": False,
        },
        "decoding": {"max_tokens": 1024, "temperature": 0.6, "top_p": 0.95, "seed": 42},
        "benchmarks": {
            "livebench": {
                "enabled": True,
                "release_date": "2024-11-25",
                "categories": ["instruction_following", "data_analysis"],
                "max_connections": 16,
            },
            "sanity_mmlu": {
                "dataset": "cais/mmlu",
                "subset": "all",
                "split": "test",
                "sample_size": 100,
                "seed": 42,
                "warmup_requests": 3,
            },
            "private_holdout": {"enabled": False, "path": "eval_sets/private_holdout.jsonl"},
        },
        "scoring": {
            "weights": {
                "livebench": 0.60,
                "format_compliance": 0.15,
                "general_retention": 0.15,
                "inference_efficiency": 0.10,
            },
            "private_holdout_weight": 0.20,
            "efficiency_cap_ratio": 1.25,
            "retention_catastrophic_floor": 0.50,
        },
    }
    for dotted, value in overrides.items():
        _set_dotted(document, dotted, value)
    return document


def _set_dotted(document: dict[str, Any], dotted: str, value: Any) -> None:
    parts = dotted.split("__")
    cursor = document
    for part in parts[:-1]:
        cursor = cursor[part]
    cursor[parts[-1]] = value


def write_safetensors(path: Path, shapes: dict[str, Sequence[int]] | None = None) -> Path:
    """Write a real safetensors file whose tensor shapes drive the parameter audit."""
    shapes = shapes or {"weight": (8, 8)}
    path.parent.mkdir(parents=True, exist_ok=True)
    tensors = {name: np.zeros(tuple(shape), dtype=np.float32) for name, shape in shapes.items()}
    save_file(tensors, str(path))
    return path


def write_model_dir(
    root: Path,
    *,
    shapes: dict[str, Sequence[int]] | None = None,
    config: dict[str, Any] | None = None,
) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    config = (
        config
        if config is not None
        else {"model_type": "qwen3", "architectures": ["Qwen3ForCausalLM"]}
    )
    (root / "config.json").write_text(json.dumps(config), encoding="utf-8")
    write_safetensors(root / "model.safetensors", shapes)
    return root


def write_adapter_dir(
    root: Path,
    *,
    shapes: dict[str, Sequence[int]] | None = None,
    adapter_config: dict[str, Any] | None = None,
) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    adapter_config = adapter_config or {
        "base_model_name_or_path": BASE_MODEL,
        "r": 16,
        "peft_type": "LORA",
    }
    (root / "adapter_config.json").write_text(json.dumps(adapter_config), encoding="utf-8")
    write_safetensors(root / "adapter_model.safetensors", shapes)
    return root


def write_manifest(path: Path, **fields: Any) -> Path:
    payload: dict[str, Any] = {
        "display_name": "Team Alpha",
        "technique": "grpo-lora",
        "submission_type": "local_weights",
        "model_source": "weights",
        "revision": None,
        "system_prompt": None,
        "notes": "Synthetic fixture.",
    }
    payload.update(fields)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return path


@dataclass
class FakeRemote:
    """Stand-in for ``HuggingFaceRemote``: deterministic, offline, and explicit about failures."""

    texts: dict[tuple[str, str], str] = field(default_factory=dict)
    parameters: dict[str, int] = field(default_factory=dict)
    files: dict[str, list[tuple[str, int]]] = field(default_factory=dict)
    failures: dict[str, str] = field(default_factory=dict)

    def _maybe_fail(self, repo: str) -> None:
        from hackathon_eval.validator import RemoteError

        if repo in self.failures:
            raise RemoteError(self.failures[repo])

    def fetch_text(self, repo: str, filename: str, revision: str | None) -> str:
        self._maybe_fail(repo)
        try:
            return self.texts[(repo, filename)]
        except KeyError:  # pragma: no cover - defensive
            from hackathon_eval.validator import RemoteError

            raise RemoteError(f"{repo}: no fixture for {filename}") from None

    def total_parameters(self, repo: str, revision: str | None) -> int | None:
        self._maybe_fail(repo)
        return self.parameters.get(repo)

    def list_files(self, repo: str, revision: str | None) -> Sequence[tuple[str, int]]:
        self._maybe_fail(repo)
        return self.files.get(repo, [])


def remote_for_adapter(
    repo: str = "alice/qwen3-0.6b-grpo",
    revision: str = "a1b2c3d4e5f6",
    base_model: str = BASE_MODEL,
) -> FakeRemote:
    adapter_config = {"base_model_name_or_path": base_model, "r": 16, "peft_type": "LORA"}
    return FakeRemote(
        texts={(repo, "adapter_config.json"): json.dumps(adapter_config)},
        parameters={repo: 1_048_576, base_model: BASE_PARAMS},
        files={
            repo: [
                ("adapter_config.json", 512),
                ("adapter_model.safetensors", 4_194_304),
            ]
        },
    )
