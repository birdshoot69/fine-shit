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

# 2. Install the evaluator stack: extras for the harness and the pinned GPU set, then LiveBench,
#    then restore the datasets/transformers pins the results were produced with
uv pip install -e ".[dev,gpu,data]"
uv pip install "inspect-ai==0.3.295"
uv pip install "git+https://github.com/UKGovernmentBEIS/inspect_evals.git@463b5bd38e1b2c537a9ba771770912e248cc5882#subdirectory=packages/livebench"
uv pip install "datasets==3.6.0" "transformers==4.51.3"
```

The `inspect_evals` install is pinned to a commit, not `main`: the LiveBench task carries its own
dataset revisions, and a moving ref could re-point the grader at a different question pool than the
frozen split was built from (see `docs/dataset-audit.md`).

The versions live in `pyproject.toml` extras: `gpu` (the pinned vLLM/torch/transformers/pynvml
set), `data` (datasets), and `livebench` (inspect-ai plus the LiveBench package). The LiveBench
package declares `datasets>=4.8.5`, which conflicts with the `datasets==3.6.0` pin every published
result was produced under, so LiveBench must install after the rest and the pins are restored
afterwards. `make eval-setup` performs exactly these steps (it runs `colab/setup_colab.sh`, the
same script the Colab launcher uses), keeping a judging machine and Colab identical. A web or test
machine needs none of that: `make setup` installs only `.[dev,data]`.

Without activating the venv, every command is also available as `.venv/bin/hackathon-eval`.

Training is separate: `make train-setup` installs the `train` extra (torch, transformers, peft,
accelerate). The optional web UI needs only the core install.

## Collecting submissions

`make web` serves the submission and leaderboard UI at `http://127.0.0.1:8080`. The backend writes
`submissions/<team>/submission.yaml`, saves uploaded weights next to it, and runs the CPU-only
validator. **Evaluation is Colab-only and automatic**: when validation passes, the backend creates a
temporary git ref containing that submission and runs `colab/run_on_colab.sh --teams <team>`. The
remote run computes the full T4 holdout baseline and scores the submission in the same session, then
the backend imports the result directly into the leaderboard. The local server never starts vLLM and
needs no GPU.

The Colab dispatcher needs the `colab` CLI installed and authenticated; server code changes must be
committed. Complete local weight uploads must include the tokenizer files
(`tokenizer_config.json` and `tokenizer.json`). Very large uploaded checkpoints should instead be
published to the Hugging Face Hub and submitted as a pinned link, because the temporary Colab ref is
a git push.

## Running on Colab (T4, 16 GB)

The Colab path uses the Colab CLI's one-shot `run` command. From a clean, pushed checkout:

```bash
bash colab/run_on_colab.sh                 # full holdout evaluation on a T4
bash colab/run_on_colab.sh --smoke-test    # quick wiring run, not a holdout score
bash colab/run_on_colab.sh --teams team_alpha team_beta
```

`run_on_colab.sh` pins `REF` to the current commit, calls
`colab run --gpu T4 --timeout 43200`, and by default keeps the VM just long enough to download
`results.tar.gz` into `results-colab/<session>/`. Set `DOWNLOAD=0` to let the VM self-clean without
artifacts, or `KEEP=1` to leave it running for inspection. The launcher refuses a dirty worktree,
because the remote clone would not see uncommitted changes.

`colab/run_evaluation.py` is what runs on the VM. It clones the repository at that ref, runs
`setup_colab.sh`, downloads the frozen split published on the Hugging Face Hub
(`data_artifact` in the challenge config) and verifies it, starts vLLM once through
`check_server.py`, then runs the full baseline, the batch (`run-all --continue-on-error`), the
leaderboard, and `env_report.py`. A judged run needs `HF_TOKEN` (read access to the private holdout
repository) in the launcher's environment; `run_on_colab.sh` forwards it to the VM as `--env` and
redacts it from every printed command. `DATA_TAG` overrides the artifact tag. Without the token,
smoke mode regenerates the split locally (loudly, never a holdout score) and judged mode refuses to
start. Nothing regenerates the split silently: the scoring inputs are the same artifact every
participant trained against.

The Colab launcher needs the Colab CLI: `uv tool install google-colab-cli`, then an authenticated
`colab` account (`colab sessions` verifies it).

| Script | What it does |
| --- | --- |
| `colab/run_on_colab.sh` | Local launcher: pins the current commit, runs `colab run --gpu T4`, downloads the results archive, and stops the VM. |
| `colab/run_evaluation.py` | The script that runs on the fresh VM: clone, setup, holdout verification, vLLM check, full baseline/batch, leaderboard, environment report, archive. |
| `colab/check_runtime.sh` | Fails loudly (with the exact Colab instruction) unless a GPU with compute capability ≥ 7.5 is attached; checks the harness interpreter (`.venv/bin/python`, falling back to `python3` before setup) and prints VRAM, driver and compute capability. |
| `colab/setup_colab.sh` | Installs `uv` if needed, creates the 3.11 venv, installs the pinned evaluator stack (extras, then LiveBench, then the restored pins), asserts CUDA is visible, and prints resolved versions. Nothing data-related: the split comes from the published artifact. **Idempotent**: a marker keyed to `pyproject.toml` and this script (which pins the `inspect_evals` commit) makes a second run a no-op and reinstalls on a pin bump. |
| `colab/run_eval.sh` | The thin in-VM wrapper: `validate`, `validate-all`, `baseline`, `run <team>`, `run-all`, `leaderboard`, with `--smoke-test` passthrough, always against `configs/challenge.colab-t4.yaml`. |
| `colab/check_server.py` | Starts `vllm serve` once, waits for `/health` and the served model, prints peak VRAM, tears the process group down. This is the "does the model load on this card" check. |
| `colab/link_results.sh` | Optional for a long-lived manual session: symlinks `results/` into a mounted Google Drive folder. `run_on_colab.sh` already archives and downloads results. |
| `colab/env_report.py` | The copy-pasteable ENVIRONMENT REPORT: GPU, VRAM, driver, versions, dtype, split manifest, scoring scopes, peak VRAM and wall clock, every team's status, leaderboard path. |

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
| `setup_colab.sh` | 6–15 min | vLLM + torch download, then the split download |
| `baseline --smoke-test` | 3–6 min | weight download and load, then ~20 requests |
| `run <team> --smoke-test` | 1–3 min | weights already cached |
| `baseline --force` (full) | 25–60 min | 350 LiveBench items + 30 MMLU holdout items (100 without holdout) |
| `run-all --force --continue-on-error` (full, per team) | 25–60 min | the same, per submission |

These are estimates from the item counts on a 0.6B fp16 model and have **not** been measured (the build
machine has no GPU). Every run records `wall_clock_sec` and `peak_vram_mb`, and `colab/env_report.py`
prints them, so the first real session replaces the table above with numbers.

## Surviving a disconnect

`colab/run_on_colab.sh` downloads `results.tar.gz` when the run finishes, so the artifacts are kept
even though the one-shot VM is released. For a long-lived manual session, `colab/link_results.sh`
points `results/` at Drive instead. A new Colab VM has a new boot id, so cached team results from the
old session cannot be ranked against a new baseline: after a disconnect, re-run `baseline --force` and
then `run-all --force --continue-on-error` to re-score every team in the new session. Use the cache
(`run-all --continue-on-error` without `--force`) only when the baseline comes from the same session.
`--continue-on-error` keeps going past a team that fails validation or loses its server.

## Organizer judging-day runbook (SPEC.md §6.4)

```bash
# 1. Download the frozen published split and prove it is intact
export HF_TOKEN=...   # read access to the private holdout repository
python -m hackathon_eval.data download --config configs/challenge.colab-t4.yaml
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

On Colab, each of those is `bash colab/run_eval.sh <command>` with the same flags; the batch preflight
is `bash colab/run_eval.sh validate-all`, and the wrapper always passes
`--config configs/challenge.colab-t4.yaml`.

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
pyproject.toml               Python 3.11 pinned; gpu / livebench / data / train extras
configs/challenge.yaml       the rules, weights and limits (SPEC.md §3.1, verbatim)
configs/splits.yaml          seed and train ratio for a local regeneration
data/                        downloaded (or regenerated) split; only data/README.md is tracked
training/                    training starter: train.py, train.ipynb, README
tools/load_split.py          thin CLI over the harness split loader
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
web/                         submission and leaderboard UI plus backend (`make web`)
colab/                       Colab launcher, remote evaluator, and in-VM scripts
tests/                       hermetic; no GPU, no network, no model download
```

## Tests and CI

```bash
make test     # pytest
make lint     # ruff check src tests training tools colab
```

`tests/` covers each spec gate: `test_validator.py` (every rejection in §4.1), `test_format_parser.py`
and `test_scoring.py` (the §4.4 parser, the §5 math, the cap, the flag, the exact tie-break order),
`test_vllm_manager.py` (a real child process torn down on exit and on an exception, including a child
that ignores SIGTERM), and `test_end_to_end_mock.py` (the whole pipeline against the mock server).
`test_leaderboard.py`, `test_livebench_runner.py`, `test_cli.py` and `test_colab_scripts.py` cover the
artifacts, the inspect command and log parser, the CLI surface, and the Colab scripts (including
`setup_colab.sh`'s idempotency). `test_data.py`, `test_holdout_verifiers.py`,
`test_training_boilerplate.py` and `test_web_server.py` cover the split tooling, the holdout
verifiers, the training starter, and the web backend.

`.github/workflows/ci.yml` runs `make setup`, `make lint` and `make test` on Python 3.11 with no GPU and
no Hugging Face download.
