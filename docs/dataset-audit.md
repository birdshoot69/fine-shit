# Dataset handling audit — is the split flaky, and should it live on the Hub?

Scope: how the train/holdout dataset is produced (`src/hackathon_eval/data.py`), distributed
(`data/README.md`, `make data-publish`), consumed by the judge (`colab/`, `web/server.py`) and by
participants (`training/train.py`, `tools/load_split.py`). All experiments below were re-run in
this worktree with `make data` on 2026-12-09.

## Outcome (2026-12-09/10)

Every recommendation in the fix plan below is implemented on this branch, and the artifact is live:

- **Published**: `ButterHost/hackathon-sub1b-train` (public) and
  `ButterHost/hackathon-sub1b-holdout` (private, verified inaccessible without a token), both
  tagged `split-v2`. The train repo carries the chat-ready Parquet (`target`/`messages` baked in)
  plus the public manifest; the holdout repo carries the id lists and private manifest only — the
  holdout rows and the duplicate JSONLs are not published (nothing consumes them at runtime;
  scoring ground truth flows from upstream). `split-v1` remains on the Hub untouched as history.
  The publish step prunes stale files and round-trips the tag's exact file set byte for byte.
- **Credits**: the dataset cards cite LiveBench (paper, repository, Apache-2.0) and MMLU (paper,
  `cais/mmlu`, MIT), state the 70/30 split method (seed 42, per-source SHA-256-derived seeds,
  2024-11-25 release cutoff) and list the pinned upstream revisions.
- **Pinned**: `benchmarks.livebench.revisions` in both challenge configs; `prepare` loads by
  revision, so a local regeneration reproduces the published split (verified byte-identical), and
  the manifest records those pins (regression-tested).
- **Consumed**: the judge (`colab/run_evaluation.py`) downloads the tagged artifact and verifies
  it (`verify_published`: manifest hashes, id-list completeness); a judged run without
  `HF_TOKEN` refuses to start instead of regenerating. Proven on real T4 sessions.
- **Pinned grader**: `inspect_evals` installs from commit `463b5bd3…`, and the setup marker
  reinstalls on a pin bump.
- **Baseline re-runs** (Tesla T4, float16, full holdout scope): split-v1 → LiveBench avg 0.3416
  (IF 0.4832 / DA 0.2000), retention 0.400, format 0.8333, median 99.2 tok/s. The split-v2
  packaging changes no row membership, so the judged set is identical; `results/` records the
  current config fingerprint. Deltas versus the pre-artifact baseline are GPU sampling variance
  at temperature 0.6; the data inputs are now identical by construction.
- **Training boilerplate** (on `main`): standalone `train.py`/`train.ipynb` load the published
  split directly; the chat transformation lives in the dataset, so the files shrank and
  `build_messages` is gone.

## Verdict in three lines

1. **The split machinery is deterministic; the split inputs are not frozen.** `make data` twice on
   the same machine reproduces byte-identical files. But it downloads LiveBench at *whatever the
   Hub serves that day*, so the "frozen split" is only frozen while upstream is quiet.
2. **The judge regenerates the split from live data on every fresh Colab VM.** The published
   baseline and every team score are therefore computed over a set of questions that is a function
   of *when* the VM was provisioned, not of the challenge config.
3. **Yes, publishing to Hugging Face is the right fix** — a published, tagged split that every
   consumer (participants, Colab judge, web server) loads by revision turns the split from
   "regenerable and drifting" into a real frozen artifact. Publishing *without* also changing the
   Colab path fixes nothing: the judge must consume the artifact, not regenerate.

## What already works well

- The pure split logic is deterministic and exact: per-source seeds derived from the master seed
  (`_seed_for`), dedupe, `int(n*ratio+0.5)` rounding, sorted write. Re-run comparison in this
  worktree: all 13 data files byte-identical across two `make data` runs.
- `data-verify` recomputes hashes, counts and proves train/holdout disjointness; it passed today.
- MMLU is properly pinned: `configs/*.yaml` pins `cais/mmlu` to revision `c30699e8…`, and
  `load_mmlu_samples` passes that revision at both prepare and eval time.
- Holdout discipline is good: `load_split("holdout")` requires an explicit opt-in, holdout files
  are gitignored, the public manifest carries no holdout ids.
- `record_to_sample`-level agreement exists today between `prepare` and the grading task: both use
  the same active-set rule (added ≤ cutoff AND removal > cutoff) and both point at the same
  revisions *at this moment* (see F3).

## F1 — LiveBench is loaded at HEAD; the pool rotates and the split silently becomes a different dataset

`livebench_records()` (`src/hackathon_eval/data.py:125`) calls
`load_dataset("livebench/{category}", split="test")` with **no revision**. The revision recorded in
`split_manifest.json` is fetched *after* the download and is descriptive, not pinning.

LiveBench is a moving target. `livebench/instruction_following` has 13 commits since 2024-06; on
**2025-04-07** the entire active pool was replaced while the count stayed 200:

| revision (upload date) | rows | active at cutoff 2024-11-25 |
|---|---|---|
| `4f7ab12f` (2024-10-22) | 200 | 200 (the original questions) |
| `0868379c` (2025-04-07, current HEAD) | 400 | 200 — **all different ids** |

The rotation mechanics: the 200 original questions are marked
`livebench_removal_date = 2024-11-25` (exactly the cutoff, so our `_is_active` filter drops them)
and 200 replacement questions are backdated to `livebench_release_date = 2024-11-25`. The pool
size, and therefore every count in `data/README.md`, is invariant — only the contents rotate.
Measured on this worktree: today's split contains **zero** instruction-following questions from
the pool LiveBench served before 2025-04-07. `data_analysis` has not rotated yet (150/150 overlap).
`data-verify` cannot detect any of this: it only proves the tree matches its own manifest.

Consequence: `make data` in window A and window B produces completely different train/holdout
partitions with identical counts and a clean `data-verify`. Everyone who generated data before the
rotation trained on questions that no longer exist in the judge's pool, and nobody can tell from
any artifact. The 20 quiet months since 2025-04-07 are luck, not a guarantee — LiveBench rotated
roughly every few weeks through 2024.

## F2 — the judge regenerates the split from live data on every Colab VM

`data/*` is gitignored except `README.md`, so on every fresh Colab VM:

- `colab/setup_colab.sh` runs `python -m hackathon_eval.data prepare` when
  `data/split_manifest.json` is missing (always true on a fresh VM);
- `colab/run_evaluation.py:ensure_data()` re-runs `prepare` when the holdout id files are missing
  (again: always on a fresh VM), then `verify`.

So the holdout id filter used for scoring is regenerated from the Hub at VM-provisioning time.
Because of F1 this means:

- **Cross-team comparability is a function of the calendar.** Team A scored on Monday and team B on
  Wednesday are scored on different question sets the day a rotation lands.
- **Participant data and judge data silently diverge.** A participant's local `data/train.parquet`
  (their own `make data`) is frozen at their generation time; the judge's regenerated split is not
  the same split the moment upstream moves. There is no distribution channel today that carries
  the *same* bytes to both — `data/README.md`'s "each person can regenerate the same split without
  Hub" only holds while upstream hasn't moved.
- Two VMs provisioned minutes apart can even differ from each other if a commit lands in between.

## F3 — the holdout-id coupling turns upstream drift into a hard outage

`run_category()` (`runners/livebench_runner.py`) refuses to score when any holdout id is absent
from the inspect log (`holdout incomplete: N of M ids are absent`) and returns `score=None`, which
fails the whole category. Meanwhile the grading task's dataset revisions live in
**inspect_evals' source** (`LIVEBENCH_DATASETS` pins `0868379c…` / `31b9661f…` — the same shas our
manifest records today), and Colab installs `inspect_evals` from a **moving git ref**
(`git+...inspect_evals.git#subdirectory=packages/livebench` at `main`, resolved per VM, with the
setup marker keyed to `pyproject.toml` + script sha — *not* to the git ref).

Demonstrated in this worktree: today's 60 instruction-following holdout ids against an eval log
carrying the pre-rotation pool → **overlap 0 → the category fails hard**. Failure directions:

- LiveBench rotates, inspect_evals lags → every fresh Colab run: `prepare` regenerates holdout ids
  from the new pool, the grading task scores the old pool → total scoring outage until
  inspect_evals bumps its pins. This window is hours-to-weeks and outside this repo's control.
- A reused VM (kept session, setup marker hit) keeps the old `inspect_evals` while
  `FORCE_DATA=1` re-prepares from the new pool → the same outage locally.
- Even without rotation, teams evaluated days apart can be graded by different checker code
  (`livebench` package and `inspect_ai` float within the constraints Colab re-installs).

## Smaller warts

- **Parquet bytes are toolchain-dependent.** The same 70 rows flattened by the same
  `flatten_record` and written under `datasets==3.6.0` (what Colab pins) vs `datasets==5.2.0`
  (what a current install gets) produce different sha256. So the manifest's parquet hashes are
  only self-consistent per machine; any cross-machine comparison of manifests will spuriously
  differ on the parquet entries. JSONL files are byte-stable. `data/README.md`'s claim
  ("same revisions → same files") is only true per toolchain for the parquet halves.
- **Two parallel loaders**: `hackathon_eval.data.load_split` and `tools/load_split.py` duplicate
  the split-label rules; they agree today and must be kept in sync by hand.
- `push_to_hub` uploads only the two parquet files + a minimal card. No `split_manifest.json`, no
  holdout ids, no tags, no license fields, and nothing in the repo *consumes* the Hub repos — the
  `load_dataset("your-org/...")` snippets are aspirational. The published split would be
  unverifiable by consumers as shipped.
- The Colab setup marker can keep a stale `inspect_evals` on a reused VM indefinitely.
- `Dataset.shuffle(seed=42)` for the MMLU sample depends on the `datasets` implementation's
  permutation staying stable across versions; `datasets>=2.20` floats locally while Colab pins
  3.6.0. Same risk class as the parquet hashing; pin the library or derive the sample from the
  frozen artifacts.
- `_source_revision()` is an unauthenticated API call per source on every prepare — noisy under VM
  churn, benign otherwise.

## Should the dataset move to a published Hugging Face dataset? Yes — with the pipeline changed to consume it

What publishing buys, in order of importance here:

1. **A real frozen artifact.** Upload split v1 once (train public, holdout private, exactly the
   two-repo design already coded in `push_to_hub`), tag it (`split-v1`), and record that tag in
   the config, the manifest and every result file. Consumers load by tag; versions become
   auditable and diffable (Hub commits are the history).
2. **It fixes F2** — but only if `colab/run_evaluation.py:ensure_data()` and `setup_colab.sh`
   *download the published split by tag* (judge-side `HF_TOKEN` secret) and run the existing
   verify against the downloaded tree, instead of regenerating. Publishing without this change is
   cosmetic.
3. **Distribution for participants** becomes one
   `load_dataset("org/split-train", revision="split-v1")` instead of "run make data and hope
   upstream is quiet". Training code keeps reading the local parquet; only its provenance changes.
4. **Adopting future rotations becomes a policy decision**: when LiveBench rotates, prepare a new
   split (tag `split-v2`) deliberately, re-run the affected teams, and note the change on the
   leaderboard — instead of the judge silently scoring a different dataset.
5. **Access control** for the holdout comes for free (private repo + token), which is precisely
   what the Colab judge needs and what today's gitignore-only approach cannot ship.

Do's and don'ts:

- Never make the holdout repo public; keep the two-repo design and the existing
  `--public-holdout` refusal guard.
- Publish `split_manifest.json` (counts + hashes, no holdout ids) into the public repo, and the
  holdout ids + private manifest into the private repo, at the same tag. Publish the JSONL files
  too — they are the byte-stable verification format.
- After publishing, the parquet hash problem disappears: the publisher's file is canonical and
  consumers verify *downloaded* bytes against the published manifest.
- Keep the license caveat on the cards and add explicit license fields (LiveBench and MMLU terms
  apply to redistribution).
- Publish from the machine that generated the split; do not "re-prepare on the Hub" from another
  machine.

## Minimal fix plan (ranked by leverage)

1. **Pin LiveBench revisions in both challenge configs** (today's shas: `0868379c…` for
   instruction_following, `31b9661f…` for data_analysis) and pass
   `load_dataset(..., revision=settings.livebench_revision)` in `livebench_records()`. Small
   change, kills F1's open-endedness; matches what inspect_evals already pins.
2. **Publish split v1** (train public + manifest; holdout private + ids + private manifest), tag
   both repos, record the tag in configs and result artifacts.
3. **Make the Colab judge consume the published split** (`ensure_data` downloads by tag + verify);
   keep local `prepare` as an explicitly flagged fallback.
4. **Pin the grading stack**: install `inspect_evals` (and the livebench checkers) from a pinned
   commit, not `main`; include the resolved versions in the setup marker so a reused VM cannot mix
   toolchains.
5. Record pyarrow + python versions in `split_manifest.json`; add a regression test that fails at
   prepare time if the config's LiveBench revisions diverge from the grading task's pinned shas.
6. Collapse the duplicated loaders (`tools/load_split.py` → thin CLI over the harness loader).
