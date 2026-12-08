# hackathon-eval

The judging harness for the **Sub-1B LLM Fine-Tuning Hackathon**: teams submit a manifest plus a model,
and it validates the submission, serves it with vLLM, scores it and publishes the leaderboard. It does
not train anything.

- **Competing?** [docs/participant-guide.md](docs/participant-guide.md) — how to write a manifest, every
  rejection reason, and how to self-test on a free T4.
- **Judging?** [docs/judging-day.md](docs/judging-day.md) — the judging machine, the Colab path, the
  organizer runbook.

## Quickstart (no GPU)

```bash
make setup   # create the pinned Python 3.11 virtualenv and install the harness with its dev extras
make test    # the hermetic suite: no GPU, no network, no model download
make demo    # the whole pipeline against a local mock model server, then print where it landed
```

`make demo` runs the real validator, both runners, the scoring and the leaderboard against
`hackathon_eval.mockserver`. Its LiveBench score is a fixture, because `inspect_evals` is optional;
everything else is the code a judging run uses.

## If you are competing

1. **Fine-tune outside the harness.** The base model is `Qwen/Qwen3-0.6B`, and the total parameter
   count — base plus adapter for a LoRA — must stay strictly under 1B.
2. **Publish the model** in one of three ways: a merged Hugging Face repo pinned to a commit SHA, a
   local weights directory inside `submissions/<team_id>/`, or a LoRA adapter against the challenge
   base model.
3. **Write `submissions/<team_id>/submission.yaml`.** Copy `submissions/_template/`; the full schema
   and a copyable manifest for each type are in the guide.
4. **Validate it:** `hackathon-eval validate submissions/<team_id>/submission.yaml` — no GPU, and it
   catches every anti-cheat rejection with a machine-readable reason.
5. **Self-test on a free T4:** `hackathon-eval baseline --smoke-test`, then
   `hackathon-eval run <team_id> --smoke-test`, in the same Colab session — `run` refuses a baseline
   from another GPU or another session.

## If you are judging

1. Open `colab/hackathon_eval_colab.ipynb` on a T4 runtime.
2. `bash colab/setup_colab.sh` — installs the pinned environment; a second run is a no-op.
3. `for f in submissions/*/submission.yaml; do hackathon-eval validate "$f"; done` — fail fast, before
   any GPU time.
4. `bash colab/run_eval.sh baseline --force` — the canonical baseline on this card.
5. `bash colab/run_eval.sh run-all --continue-on-error` — skips cached successes and resumes after a
   disconnect.
6. `bash colab/run_eval.sh leaderboard` — writes the three artifacts.

## What the score is

With `B` the LiveBench average, `F` format compliance, `R` MMLU retention and `E` efficiency:

```text
E     = min(median_tps / base_median_tps, 1.25) / 1.25    # matching the base = 0.80, +25% = 1.00
score = 100 × (0.60·B + 0.15·F + 0.15·R + 0.10·E)
```

| Component | Weight | What it measures |
| --- | --- | --- |
| LiveBench `B` | 0.60 | 200 `instruction_following` + 150 `data_analysis` items |
| Format compliance `F` | 0.15 | balanced `<think>` tags and a final answer the parser can read |
| MMLU retention `R` | 0.15 | 100 MMLU items, read against the base model's own retention |
| Efficiency `E` | 0.10 | median tokens/sec against the base model on the same GPU |

With `benchmarks.private_holdout.enabled` the benchmark term becomes `0.40·B + 0.20·H`. Ties break on
the 2dp-rounded score, then `livebench_avg`, then `retention_accuracy`, then `median_tps`.

| Status | Meaning |
| --- | --- |
| `SUCCESS` | Validated, served, evaluated and scored |
| `FAILED_VALIDATION` | A schema, path, untrusted-code, parameter-count or system-prompt check failed |
| `SERVER_STARTUP_ERROR` | vLLM never became ready inside `startup_timeout_sec` |
| `EVAL_TIMEOUT` | A LiveBench category hit its 3600 s subprocess bound |
| `RUNTIME_ERROR` | Anything else; the message is in the record |

Nothing is dropped silently: every non-`SUCCESS` submission appears in the Failed / Disqualified table.
`FORGETTING_WARNING` flags a model whose MMLU retention fell below 50% of the base model's.

## Commands

| Command | Purpose | Flags |
| --- | --- | --- |
| `validate <path>` | Anti-cheat and schema checks, no GPU | `--config`, `--output-dir` |
| `baseline` | Evaluate the untouched base model → `results/baseline.json` | `--smoke-test`, `--force`, `--config`, `--output-dir` |
| `run <team_id>` | Validate and evaluate one submission | `--smoke-test`, `--force`, `--config`, `--submissions-dir`, `--output-dir` |
| `run-all` | Every submission in turn, skipping cached `SUCCESS` runs | `--smoke-test`, `--force`, `--continue-on-error`, `--config`, `--submissions-dir`, `--output-dir` |
| `leaderboard` | Recompute and write the three artifacts | `--config`, `--output-dir` |

`--smoke-test` cuts the work to 5 LiveBench items per category and 10 MMLU items.

## Docs

| File | What is in it |
| --- | --- |
| [docs/participant-guide.md](docs/participant-guide.md) | The three submission types with copyable manifests, every check and reason, self-testing, troubleshooting |
| [docs/judging-day.md](docs/judging-day.md) | Judging install, Colab scripts, the T4 dtype gotcha, the same-session baseline rule, expected runtime, the runbook |
| [docs/implementation-notes.md](docs/implementation-notes.md) | The 16 places where the spec left room and the reading that was implemented |
| [SPEC.md](SPEC.md) | The engineering contract, verbatim |

## Not verified

- The build machine has no GPU, so `vllm serve` on a T4 and live LiveBench scoring through the
  `inspect` provider are unmeasured; everything the GPU phase needs is config-driven.
- The Colab notebook has not been executed on Colab. Its scripts were checked locally (`bash -n`, the
  idempotency short-circuit, and that every file it calls exists).
- Every runtime figure is an estimate from item counts, not a measurement.
