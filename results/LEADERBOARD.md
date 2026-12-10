# Sub-1B LLM Fine-Tuning Hackathon — Leaderboard

Composite score (0–100) = 100 × (0.60·LiveBench + 0.15·Format + 0.15·Retention + 0.10·Efficiency).
Efficiency = min(median_tps / base_median_tps, 1.25) / 1.25: matching the base model earns 0.80, beating it by the cap earns 1.00.

**Baseline** — untouched `Qwen/Qwen3-0.6B` on Tesla T4, float16: LiveBench 0.3416 · MMLU retention 40.0% · median 99.2 tok/s.

## Ranked

_No team completed a scored run._

_0 team(s) ranked · 1 failed or disqualified._

## Failed / Disqualified

| Team | Status | Reason |
|---|---|---|
| Team Example (`team_example`) | FAILED_VALIDATION | MODEL_PATH_NOT_FOUND: model_source 'weights' is not a directory under /content/fine-shit/submissions/team_example |

## Scoring configuration

- Weights: LiveBench 0.6 · Format compliance 0.15 · General retention 0.15 · Inference efficiency 0.1
- Private holdout: disabled
- Efficiency cap ratio 1.25 · catastrophic-forgetting floor 0.5
- Config fingerprint `sha256:247e8627e599041434eaafb0866ade003ecc255a936b5a8d5e110870157d9b42`
