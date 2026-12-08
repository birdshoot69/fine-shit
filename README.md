# Sub-1B LLM Fine-Tuning Hackathon

Evaluation harness for fine-tuned models under 1B parameters. The harness validates each submission,
serves it with vLLM, runs the evaluation suites, and publishes one leaderboard.

## Model (fixed)

| | |
| --- | --- |
| Base model | `Qwen/Qwen3-0.6B` |
| Parameter limit | strictly under 1B total parameters (base plus adapter for a LoRA) |
| Weight format | Hugging Face safetensors only |
| Context limit | 8192 tokens |

The base model is fixed. Only fine-tunes of `Qwen/Qwen3-0.6B` are evaluated: no other base models,
architectures, parameter sizes, or serialization formats (no GGUF, ONNX, or quantized exports).
Participants do not write inference code, a server, or a Docker image. The harness serves the weights
itself through an OpenAI-compatible vLLM endpoint.

## What participants submit

Two things: the model weights and one manifest file.

1. **Model weights**, delivered in one of these ways:
   - a merged Hugging Face repo, pinned to a commit SHA;
   - a local safetensors directory under `submissions/<team>/`;
   - a LoRA adapter against `Qwen/Qwen3-0.6B`.
2. **`submissions/<team>/submission.yaml`**, copied from `submissions/_template/`:

| Field | Meaning |
| --- | --- |
| `display_name` | Name shown on the leaderboard |
| `technique` | Free-form tag, for example `sft`, `dpo`, `grpo`, `distill` |
| `submission_type` | `merged_hf`, `local_weights`, or `lora_adapter` |
| `model_source` | Hugging Face repo ID or weights file |
| `revision` | Required commit SHA for a Hugging Face repo; not a branch |
| `system_prompt` | Optional, at most 512 characters; used for the MMLU and holdout suites only |
| `notes` | Short description of the fine-tune |

Nothing else is submitted. There is no participant-provided prompt, scoring script, endpoint, or
inference configuration. Decoding is fixed by the harness: `max_tokens` 1024, `temperature` 0.6,
`top_p` 0.95, `seed` 42.

Before any GPU time, the harness rejects a submission that fails schema or path checks, uses remote
code, exceeds the parameter limit, or supplies an unpinned revision.

## How evaluation runs

Each submission is served alone on the judging GPU. The harness sends chat-completion requests and
scores the text the model returns.

| Suite | Input | Expected output | Grading |
| --- | --- | --- | --- |
| LiveBench: `instruction_following` | LiveBench instruction prompt | Free-form text | LiveBench's own deterministic grader |
| LiveBench: `data_analysis` | LiveBench prompt with the table or data in the text | Free-form text | LiveBench's own deterministic grader |
| MMLU retention | One multiple-choice question with choices A–D | Visible answer ending `Answer: X`, `X` in A–D, balanced `<think>` tags, not truncated | Exact letter match against the ground truth |
| Private holdout (optional) | Organizer prompt | Exact text, a JSON object, or constrained text depending on the item | `exact_match`, `json_keys`, or `regex_and_forbidden` |

The MMLU prompt is fixed:

```text
Answer the following multiple-choice question. End your response with exactly 'Answer: X' where X is A, B, C, or D.

Question: {question}
A. {choice_0}
B. {choice_1}
C. {choice_2}
D. {choice_3}
```

The model output is plain message text. The harness never reads logits, token probabilities, hidden
states, or embeddings. A response that does not follow the expected format still counts as a sample,
but it is marked format-non-compliant and, for MMLU, incorrect.

## Datasets

| Suite | Dataset | Size |
| --- | --- | --- |
| Instruction following | LiveBench `instruction_following`, release `2024-11-25` | 200 items |
| Data analysis | LiveBench `data_analysis`, release `2024-11-25` | 150 items |
| General retention | `cais/mmlu`, subset `all`, split `test`, seed 42 | 100 items |
| Private holdout (optional) | Organizer JSONL with deterministic verifiers | 20–50 items |

The task types are not the same. MMLU is four-way multiple choice (`Answer: X`). LiveBench
`data_analysis` is structured generation (JSON, tables, join mappings) graded by task-specific
checkers. LiveBench `instruction_following` is constrained free-form generation with no gold answer.

## Data splits

`make data` downloads the sources and writes a deterministic 70/30 train/holdout split:

| Partition | Share | Records | LiveBench IF | LiveBench DA | MMLU |
| --- | --- | --- | --- | --- | --- |
| Train | 70% | 315 | 140 | 105 | 70 |
| Holdout | 30% | 135 | 60 | 45 | 30 |

The seed and ratio are in `configs/splits.yaml`. `make data-verify` recomputes hashes and proves the
partitions are disjoint. The holdout lives in `data/holdout/`, is gitignored, and is never published.

`make data` also writes flat Parquet: `data/train.parquet` (315 rows) and `data/holdout.parquet`
(135 rows). Load them with `datasets.load_dataset("parquet", data_files=...)`, or publish them with
`make data-push TRAIN_REPO=... HOLDOUT_REPO=...` to a public train repo and a private holdout repo.

When the holdout files exist, the harness scores LiveBench and MMLU on the holdout ids and records
`livebench_scopes` and `retention_scope` in every result. Without them it scores the full source.
`--smoke-test` cannot select LiveBench holdout ids, so LiveBench smoke scores use the full source;
MMLU smoke scores use the holdout sample. See [data/README.md](data/README.md) for the layout,
loading API, and leak rules.

## Metrics

| Metric | What it measures | Weight |
| --- | --- | --- |
| LiveBench average (`B`) | Mean score across the two LiveBench categories | 0.60 |
| Format compliance (`F`) | Share of MMLU responses that stop cleanly, balance `<think>` tags, and end with `Answer: X` | 0.15 |
| General retention (`R`) | MMLU accuracy | 0.15 |
| Inference efficiency (`E`) | Median tokens per second relative to the base model | 0.10 |

Composite score (0–100):

```text
E     = min(median_tps / base_median_tps, 1.25) / 1.25
score = 100 × (0.60·B + 0.15·F + 0.15·R + 0.10·E)
```

If the private holdout is enabled, the benchmark weight splits into `0.40·B + 0.20·H`, where `H` is
holdout accuracy.

### How the inference score works

No extra artifact is needed for efficiency. It is measured from the same MMLU run that produces
retention and format compliance:

1. The harness sends 3 warm-up requests and discards them, so CUDA graph compilation and KV-cache
   initialization do not distort the numbers.
2. It sends the 100 MMLU questions one at a time and records, per request, the completion token
   count from the API response and the wall-clock elapsed time.
3. Per-request speed is `completion_tokens / elapsed_sec`; `median_tps` is the median over the 100
   requests.
4. The untouched base model is measured the same way, in the same GPU session, giving
   `base_median_tps`.
5. `E = min(median_tps / base_median_tps, 1.25) / 1.25`, so matching the base model scores 0.80 and
   being 25% faster scores 1.00. Faster than 25% is capped.

Also recorded per run: `livebench_delta` (`B − base_livebench_avg`), `p95_latency_sec`,
`mean_completion_tokens`, `peak_vram_mb` and `wall_clock_sec`.

## Output

`results/` contains `baseline.json`, `runs/<team>/result.json`, the raw traces
(`sanity_traces.jsonl`, `holdout_traces.jsonl`), and the published `LEADERBOARD.md`,
`leaderboard.csv` and `summary.json`.
