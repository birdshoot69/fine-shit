# Sub-1B LLM Fine-Tuning Hackathon

Evaluation harness for fine-tuned models under 1B parameters. Every submission is served with vLLM,
scored programmatically, and ranked on a single leaderboard.

## Model

| | |
| --- | --- |
| Base model | `Qwen/Qwen3-0.6B` |
| Parameter limit | strictly under 1B total parameters |
| Accepted submissions | merged HF weights, local checkpoint, or LoRA adapter |

## Datasets

| Suite | Dataset | Size |
| --- | --- | --- |
| Instruction following | LiveBench `instruction_following` (release `2024-11-25`) | 200 items |
| Data analysis | LiveBench `data_analysis` (release `2024-11-25`) | 150 items |
| General retention | `cais/mmlu`, subset `all`, split `test`, seed 42 | 100 items |
| Private holdout (optional) | Organizer JSONL with exact-match, JSON-key and regex checks | configured by organizer |

## Metrics

| Metric | What it measures | Weight |
| --- | --- | --- |
| LiveBench average (`B`) | Mean score across the two LiveBench categories | 0.60 |
| Format compliance (`F`) | Share of responses that stop cleanly, balance `<think>` tags, and end with `Answer: X` | 0.15 |
| General retention (`R`) | MMLU accuracy, reported against the base model | 0.15 |
| Inference efficiency (`E`) | Median tokens/sec relative to the base model, capped at 1.25x | 0.10 |

Composite score (0–100):

```text
E     = min(median_tps / base_median_tps, 1.25) / 1.25
score = 100 × (0.60·B + 0.15·F + 0.15·R + 0.10·E)
```

If the private holdout is enabled, the benchmark weight splits into `0.40·B + 0.20·H`, where `H` is
holdout accuracy.

Also recorded per run: `livebench_delta` (`B − base_livebench_avg`), `median_tps`,
`p95_latency_sec`, `peak_vram_mb` and `wall_clock_sec`.

## Output

`results/` contains `baseline.json`, `runs/<team_id>/result.json`, and the published
`LEADERBOARD.md`, `leaderboard.csv` and `summary.json`.
