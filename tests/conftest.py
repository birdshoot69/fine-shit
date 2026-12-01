"""Shared pytest fixtures."""

from __future__ import annotations

import pytest

from hackathon_eval.config import ChallengeConfig
from support import challenge_dict


@pytest.fixture
def challenge() -> ChallengeConfig:
    return ChallengeConfig.model_validate(challenge_dict())
