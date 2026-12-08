# Judging day

Everything an organizer needs: how to install the harness on a judging machine, how to run the batch on
Colab, what the T4 forces, and the order to do it in.

## Judging machine install (SPEC.md §6.2)

Requires Linux, an NVIDIA GPU (16 GB+ VRAM recommended; 8 GB works for a 0.6B model at reduced
concurrency), CUDA 12.x, and `uv`.

```bash
# 1. Create a pinned Python 3.11 environment
uv venv --python 3.11 .venv
source .venv/bin/activate

# 2. Install harness + core dependencies
uv pip install -e ".[dev]"
uv pip install "vllm>=0.8.5" "transformers>=4.51.0" "safetensors" "pynvml" "datasets" "openai" "inspect-ai" "pydantic>=2" "typer" "pyyaml"

# 3. Install inspect_evals LiveBench package
uv pip install "git+https://github.com/UKGovernmentBEIS/inspect_evals.git#subdirectory=packages/livebench"
```

The same sets are available as extras: `gpu = [vllm, transformers, pynvml]` and
`livebench = [inspect-ai, livebench@git]`, with `datasets` in `data`. The command above is the
canonical install; the extras mirror it so a single `uv pip install -e ".[dev,gpu,livebench,data]"`
also works.

Without activating the venv, every command is also available as `.venv/bin/hackathon-eval`.

## Running on Colab (T4, 16 GB)

The Colab path is the primary judging path: `colab/hackathon_eval_colab.ipynb` runs the whole harness
on a free T4. The notebook contains **no harness logic** — every cell displays something or calls a
script below, so a failure is reproducible from a plain shell.

| Script | What it does |
| --- | --- |
| `colab/check_runtime.sh` | Fails loudly (with the exact Colab instruction) unless a GPU with compute capability ≥ 7.5 is attached; prints VRAM, driver and compute capability. |
| `colab/setup_colab.sh` | Installs `uv` if needed, creates the 3.11 venv, installs `-e ".[dev,gpu]"`, `datasets`, `inspect-ai` and the LiveBench git package, asserts CUDA is visible, prints resolved versions. **Idempotent**: a marker keyed to `pyproject.toml` makes a second run a no-op. |
| `colab/run_eval.sh` | The thin wrapper the notebook calls: `baseline`, `run <team>`, `run-all`, `leaderboard`, with `--smoke-test` passthrough, always against `configs/challenge.colab-t4.yaml`. |
| `colab/check_server.py` | Starts `vllm serve` once, waits for `/health` and the served model, prints peak VRAM, tears the process group down. This is the "does the model load on this card" check. |
| `colab/link_results.sh` | Optional: symlinks `results/` into a mounted Google Drive folder so a disconnect does not lose a run. Run it **before** the baseline. |
| `colab/env_report.py` | The copy-pasteable ENVIRONMENT REPORT: GPU, VRAM, driver, versions, dtype, peak VRAM and wall clock per phase, every team's status, leaderboard path. |

## The T4 gotcha: no bfloat16

The T4 is Turing, compute capability 7.5, and has **no bfloat16 support**. vLLM refuses the spec's
default outright:

```text
ValueError: Bfloat16 is only supported on GPUs with compute capability >= 8.0
```

So `configs/challenge.colab-t4.yaml` changes exactly two values from `configs/challenge.yaml` —
`vllm.dtype: float16` and `vllm.gpu_memory_utilization: 0.90` — and nothing else. Every `result.json`,
`baseline.json` and the leaderboard record the dtype the score was produced at, so a score can always be
traced to its precision. `dtype` is a config dial end to end: it is passed to `vllm serve` and recorded
beside the fingerprint.

## The baseline and the teams must share a session

The efficiency term is `median_tps / base_median_tps`, measured on the same card. A baseline from
another GPU — or from another Colab session that happened to draw a different GPU — makes every
efficiency score meaningless. `run` and `run-all` therefore refuse to start when `results/baseline.json`
is missing, records a different GPU name, or records a different session
(`/proc/sys/kernel/random/boot_id`). Compute the baseline first, then the teams, in one session.

## Expected runtime (estimates, not measurements)

Item counts are fixed by the config: 200 `instruction_following` + 150 `data_analysis` LiveBench
items. A scored run averages the 60 + 45 holdout items when `data/holdout/` is present, but inspect
still generates all 350 items and the harness filters the log afterwards. MMLU runs 30 holdout items
when present, otherwise the 100-item sample. A smoke run is 5 per LiveBench category and 10 MMLU items.

| Step | T4 estimate | What dominates |
| --- | --- | --- |
| `setup_colab.sh` | 5–12 min | vLLM + torch download |
| `baseline --smoke-test` | 3–6 min | weight download and load, then ~20 requests |
| `run <team> --smoke-test` | 1–3 min | weights already cached |
| `baseline --force` (full) | 25–60 min | 350 LiveBench items + 30 MMLU holdout items (100 without holdout) |
| `run-all --force` (full, per team) | 25–60 min | the same, per submission |

These are estimates from the item counts on a 0.6B fp16 model and have **not** been measured (the build
machine has no GPU). Every run records `wall_clock_sec` and `peak_vram_mb`, and `colab/env_report.py`
prints them, so the first real session replaces the table above with numbers.

## Surviving a disconnect

Colab sessions die. `colab/link_results.sh` points `results/` at Drive; `run-all` skips cached `SUCCESS`
runs unless `--force`, so re-running after a disconnect resumes instead of starting over.
`hackathon-eval run-all --continue-on-error` also keeps going past a team that fails validation or loses
its server.

## Organizer judging-day runbook (SPEC.md §6.4)

```bash
# 1. Prepare the private holdout on the judging machine and prove it is disjoint
make data
make data-verify

# 2. Freeze configs/challenge.yaml and verify GPU is idle
nvidia-smi

# 3. Validate all submissions upfront (fast fail on bad manifests before burning GPU time)
for f in submissions/*/submission.yaml; do hackathon-eval validate "$f"; done

# 4. Compute canonical baseline on the judging GPU
hackathon-eval baseline --force

# 5. Run full batch evaluation (idempotent: safe to resume if interrupted)
hackathon-eval run-all --continue-on-error

# 6. Generate final shareable leaderboard
hackathon-eval leaderboard --output-dir results/
```

On Colab, each of those is `bash colab/run_eval.sh <command>` with the same flags; the wrapper always
passes `--config configs/challenge.colab-t4.yaml`.

## What lands in `results/`

| Path | Contents |
| --- | --- |
| `results/baseline.json` | The canonical baseline: GPU, session, dtype, metrics, fingerprint |
| `results/runs/<team_id>/result.json` | Status, metrics, every weight applied, the manifest fingerprint |
| `results/runs/<team_id>/sanity_traces.jsonl` | One line per MMLU item: prompt, raw output, tag balance, parse result, latency |
| `results/runs/<team_id>/holdout_traces.jsonl` | The same for the private holdout, when enabled |
| `results/runs/<team_id>/vllm.log`, `inspect_logs/<category>/` | Server log and the raw LiveBench run logs |
| `results/LEADERBOARD.md`, `leaderboard.csv`, `summary.json` | The three published artifacts, with a Failed / Disqualified table |

`hackathon-eval leaderboard` recomputes every composite from the stored metrics, the baseline and the
current `challenge.yaml`, so freezing the config and regenerating is the authoritative ranking.

## Repository layout

```text
SPEC.md                      the engineering contract, verbatim
pyproject.toml               Python 3.11 pinned; gpu / livebench / data extras
configs/challenge.yaml       the rules, weights and limits (SPEC.md §3.1, verbatim)
configs/challenge.colab-t4.yaml  the T4 profile: dtype float16, gpu_memory_utilization 0.90
submissions/_template/       copyable participant manifest
submissions/team_example/    an example whose weights are deliberately absent
src/hackathon_eval/
  cli.py                     the five commands
  config.py                  Pydantic models for both YAML contracts
  validator.py               the five anti-cheat checks and the fingerprint
  vllm_manager.py            subprocess lifecycle, readiness, VRAM telemetry, teardown
  runners/livebench_runner.py  Suite A through the inspect CLI, plus the log parser
  runners/sanity_runner.py     Suite B: MMLU retention, format compliance, speed
  runners/holdout_runner.py    Suite C: exact_match, json_keys, regex_and_forbidden
  scoring.py                 result records, the format parser, composite math, tie-breaks
  leaderboard.py             LEADERBOARD.md, leaderboard.csv, summary.json
  mockserver.py              local OpenAI-compatible mock model server
  demo.py                    the GPU-free end-to-end path (`make demo`)
colab/                       the Colab runtime layer (scripts + notebook)
tests/                       hermetic; no GPU, no network, no model download
```

## Tests and CI

```bash
make test     # pytest
make lint     # ruff check src tests
```

`tests/` covers each spec gate: `test_validator.py` (every rejection in §4.1), `test_format_parser.py`
and `test_scoring.py` (the §4.4 parser, the §5 math, the cap, the flag, the exact tie-break order),
`test_vllm_manager.py` (a real child process torn down on exit and on an exception, including a child
that ignores SIGTERM), and `test_end_to_end_mock.py` (the whole pipeline against the mock server).
`test_leaderboard.py`, `test_livebench_runner.py`, `test_cli.py` and `test_colab_scripts.py` cover the
artifacts, the inspect command and log parser, the CLI surface, and the Colab scripts (including
`setup_colab.sh`'s idempotency).

`.github/workflows/ci.yml` runs `make setup`, `make lint` and `make test` on Python 3.11 with no GPU and
no Hugging Face download.
