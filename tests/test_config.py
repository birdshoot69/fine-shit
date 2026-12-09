"""The challenge config contract: what ``challenge.allowed_base_models`` accepts and rejects."""

from __future__ import annotations

from typing import Any

import pytest
from pydantic import ValidationError

from hackathon_eval.config import ChallengeConfig
from support import BASE_MODEL, PRETRAINED_BASE_MODEL, challenge_dict


def config(**overrides: Any) -> ChallengeConfig:
    return ChallengeConfig.model_validate(challenge_dict(**overrides))


def test_the_two_allowed_base_models_load_from_the_shipped_config():
    challenge = config()
    assert challenge.challenge.base_model == BASE_MODEL
    assert challenge.challenge.allowed_base_model_refs == (
        BASE_MODEL,
        PRETRAINED_BASE_MODEL,
    )


def test_a_missing_allowed_base_models_defaults_to_the_anchor():
    document = challenge_dict()
    del document["challenge"]["allowed_base_models"]
    challenge = ChallengeConfig.model_validate(document)
    assert challenge.challenge.allowed_base_model_refs == (BASE_MODEL,)


def test_the_anchor_must_be_among_the_allowed_base_models():
    with pytest.raises(ValidationError) as excinfo:
        config(challenge__allowed_base_models=[PRETRAINED_BASE_MODEL])
    assert "must include challenge.base_model" in str(excinfo.value)


def test_blank_and_repeated_allowed_base_models_are_rejected():
    with pytest.raises(ValidationError) as excinfo:
        config(challenge__allowed_base_models=[BASE_MODEL, PRETRAINED_BASE_MODEL, " "])
    assert "blank entry" in str(excinfo.value)

    repeated = [BASE_MODEL, PRETRAINED_BASE_MODEL, PRETRAINED_BASE_MODEL]
    with pytest.raises(ValidationError) as excinfo:
        config(challenge__allowed_base_models=repeated)
    assert "must not repeat a model" in str(excinfo.value)


def test_trailing_slash_spellings_compare_equal():
    challenge = config(
        challenge__allowed_base_models=[f"{BASE_MODEL}/", PRETRAINED_BASE_MODEL],
    )
    assert challenge.challenge.allowed_base_model_refs == (BASE_MODEL, PRETRAINED_BASE_MODEL)
