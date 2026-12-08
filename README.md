# Sub-1B LLM Fine-Tuning Hackathon

Evaluation harness for fine-tuned models under 1B parameters. Every submission is served with vLLM,
scored programmatically, and ranked on a single leaderboard. No LLM judge is used anywhere.

## Model

| | |
| --- | --- |
| Base model (fixed) | `Qwen/Qwen3-0.6B` |
| Parameter limit | strictly under 1B total parameters (base + adapter for a LoRA) |
| Accepted weight formats | merged Hugging Face checkpoint (`config.json` + `*.safetensors`) or a PEFT LoRA adapter (`adapter_config.json` + `adapter_model*.safetensors`) |
| Not accepted | any other base model, quantized weights, GGUF, ONNX, or a repository that requires `trust_remote_code` |

The base model is chosen by the organizer and is not negotiable: every submission must be a
fine-tune of `Qwen/Qwen3-0.6B`. The harness never executes participant code.

## Datasets

| Suite | Dataset | Total | Scored |
| --- | --- | --- | --- |
| Instruction following | LiveBench `instruction_following` (release `2024-11-25`) | 200 items | 60 |
| Data analysis | LiveBench `data_analysis` (release `2024-11-25`) | 150 items | 45 |
| General retention | `cais/mmlu`, subset `all`, split `test`, seed 42 | 100 items | 30 |
| Private holdout (optional) | 30 MMLU items in JSONL with deterministic verifiers | 30 items | 30 |

The organizer builds a deterministic 70/30 train/holdout split (`make data`, seed 42). Scoring uses
the 30% holdout, so the default judged set is 60 instruction-following, 45 data-analysis and 30 MMLU
items. If the holdout files are absent, the full source is scored instead (200 / 150 / 100). The
baseline and every submission must run with the same holdout files present. The train partition is
public and is never scored.

## What a participant submits

Two things:

1. **The model** — a merged Hugging Face repo pinned to a commit SHA, a local weights directory inside
   `submissions/<team_id>/`, or a LoRA adapter whose `adapter_config.json` names the challenge base
   model.
2. **`submissions/<team_id>/submission.yaml`** — a small manifest. The directory name is the
   `team_id` used on the leaderboard.

No training script, inference code, Docker image or custom model class is submitted or run.

| Field | Required | Meaning |
| --- | --- | --- |
| `display_name` | yes | Name shown on the leaderboard |
| `technique` | yes | Free-form tag (`sft`, `dpo`, `grpo`, `distill`, ...) |
| `submission_type` | yes | `merged_hf`, `local_weights` or `lora_adapter` |
| `model_source` | yes | HF repo ID, or a path relative to the manifest directory |
| `revision` | for HF repos | Full or short commit SHA; branch names such as `main` are rejected |
| `system_prompt` | no | At most 512 characters; applied to the MMLU and holdout suites only |
| `notes` | no | Short description of the training run |

```yaml
display_name: "Team Alpha"
technique: "grpo-lora"
submission_type: "lora_adapter"
model_source: "alice/qwen3-0.6b-grpo"
revision: "a1b2c3d4e5f6"
system_prompt: null
notes: "SFT for 2 epochs, then 500 GRPO steps."
```

## How evaluation works

1. **Validate.** Schema, path safety, pinned revision, no untrusted code, parameter count and system
   prompt length. This step needs no GPU; a rejected submission is recorded, not evaluated.
2. **Baseline.** The untouched `Qwen/Qwen3-0.6B` is evaluated first on the judging GPU.
3. **Serve.** Each submission is loaded alone with vLLM and exposed under the model name `<team_id>`.
   No two submissions run at the same time.
4. **Query.** The harness sends chat-completion requests and records the raw text plus timing.
5. **Grade.** Every score is computed from recorded outputs by deterministic code.
6. **Rank.** Results are written to `LEADERBOARD.md`, `leaderboard.csv` and `summary.json`.

Fixed decoding settings for every request:

| Setting | Value |
| --- | --- |
| `max_tokens` | 1024 |
| `temperature` | 0.6 |
| `top_p` | 0.95 |
| `seed` | 42 |

The input to the model is always a chat-completion request with one user message (and the optional
system prompt). The output is plain generated text; token counts and finish reason come back in the
API response.

## Suites: inputs, expected outputs, grading

| Suite | Input | Expected output | Graded by |
| --- | --- | --- | --- |
| LiveBench instruction following | Instruction plus source text | Constrained free-form text | LiveBench constraint checkers; per-item scores average to a category score in `[0, 1]` |
| LiveBench data analysis | Table or data prompt | JSON, table or join mapping | LiveBench task-specific checkers (`cta`, `tablereformat`, `tablejoin`) |
| MMLU retention | Locked multiple-choice prompt (below) | Text ending in exactly `Answer: X`, `X` in A–D | Format parser plus exact match against the correct letter |
| Private holdout | Organizer prompt | Text satisfying the stated format | `multiple_choice`, `exact_match`, `json_keys` or `regex_and_forbidden` |

The MMLU prompt is fixed:

```text
Answer the following multiple-choice question. End your response with exactly 'Answer: X' where X is A, B, C, or D.

Question: {question}
A. {choice_0}
B. {choice_1}
C. {choice_2}
D. {choice_3}
```

A response is **format-compliant** only if all three hold:

1. `finish_reason` is `stop` — it was not truncated at `max_tokens`.
2. Opening and closing `<think>` tags are balanced, with no orphaned closing tag.
3. After complete `<think>...</think>` blocks are removed, the visible text matches
   `Answer:\s*([A-D])\b`.

MMLU is scored correct only when the response is format-compliant **and** the extracted letter is
right.

## Metrics

| Metric | What it measures | Weight |
| --- | --- | --- |
| LiveBench average (`B`) | Mean of the two LiveBench category scores | 0.60 |
| Format compliance (`F`) | Share of the scored MMLU responses that are format-compliant | 0.15 |
| General retention (`R`) | Share of the scored MMLU items answered correctly | 0.15 |
| Inference efficiency (`E`) | Median tokens/sec relative to the base model, capped at 1.25x | 0.10 |

Composite score (0–100):

```text
E     = min(median_tps / base_median_tps, 1.25) / 1.25
score = 100 × (0.60·B + 0.15·F + 0.15·R + 0.10·E)
```

If the private holdout is enabled, the benchmark weight splits into `0.40·B + 0.20·H`, where `H` is
holdout accuracy.

Also recorded per run: `livebench_delta` (`B − base_livebench_avg`), `median_tps`,
`p95_latency_sec`, `mean_completion_tokens`, `peak_vram_mb` and `wall_clock_sec`.

## How the inference score works

The inference score is not a separate benchmark. It is measured from the same MMLU requests that
produce the retention and format scores:

1. Three warm-up requests run first and are discarded, so CUDA graph compilation and cache
   initialization do not pollute the numbers.
2. The scored requests then run one at a time against the served model.
3. For each request the harness records wall-clock time with `perf_counter()` and
   `completion_tokens` from the API response.
4. Per-request speed is `completion_tokens / elapsed_sec`; the reported `median_tps` is the median
   across all scored requests. `p95_latency_sec` is the nearest-rank 95th percentile of the elapsed
   times.
5. The untouched base model is measured the same way in the same session. `run` and `run-all` refuse
   to start if `results/baseline.json` is missing, came from a different GPU, or came from a
   different boot session.
6. Efficiency is `E = min(median_tps / base_median_tps, 1.25) / 1.25`: matching the base model earns
   `0.80`, and being 25% faster or more earns `1.00`.

Only completion tokens are counted, and the MMLU stream is sequential, so the number reflects
single-stream generation speed for this model on this GPU.

## Output

`results/` contains `baseline.json`, `runs/<team_id>/result.json`, raw traces for each suite,
`vllm.log`, and the published `LEADERBOARD.md`, `leaderboard.csv` and `summary.json`.
