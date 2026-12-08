# Implementation notes

Where `SPEC.md` leaves room, this is the reading that was implemented and why. None of these changes
a weight, a normalization rule, an anti-cheat check or the config schema.

1. **`<think>` tags are counted as literal strings.** §4.4 counts opening and closing tags; the
   parser counts exact occurrences and rejects an unbalanced pair. Only *complete* blocks are
   removed before the answer regex runs, so an unclosed block cannot hide an answer behind it.
2. **The composite is rounded to two decimals before it is ranked and published.** §5's first
   tie-break is the rounded value, so the rounded value is the comparison key; the raw number stays
   in `scoring.composite_score_raw` for audit.
3. **A partial LiveBench run is not a score.** If any configured category returns no numeric score,
   `livebench_avg` is `null` and the run is recorded as `EVAL_TIMEOUT` or `RUNTIME_ERROR`. Averaging
   only the categories that finished would reward a crash.
4. **A zero base-model TPS yields a zero efficiency term** instead of a division error, and anything
   at or above the 1.25× cap scores exactly 1.00.
5. **The holdout weight is carved out of the LiveBench weight** (`livebench − private_holdout_weight`),
   so with the shipped defaults the benchmark term is `0.40·B + 0.20·H` and the composite still
   maxes at 100. This is only meaningful when Suite C is a separate task set. The generated
   `data/holdout/private_holdout.jsonl` is the MMLU holdout, so enabling Suite C on it double-counts
   the MMLU items already scored by `R`; leave it disabled unless custom holdout items replace it.
6. **`system_prompt` applies to Suites B and C only.** LiveBench's prompts belong to the task and
   inspect offers no hook for a participant prompt; injecting one there would let a submission
   override benchmark instructions.
7. **The Hugging Face parameter audit uses the Hub's published safetensors metadata** (exact totals,
   no shard download). A repository that publishes none is rejected as `PARAMETER_COUNT_UNKNOWN`: an
   unauditable checkpoint is not a fair entry.
8. **`allow_trust_remote_code` and `enable_reasoning_parser` must stay false.** The first would
   execute participant code; the second would let vLLM parse away the reasoning tags the
   format-compliance check exists to audit. Both are refused at config load.
9. **`scoring.weights` must sum to 1.0.** Otherwise the 0–100 scale does not mean what it says.
10. **`submissions/team_example` points at a local weights directory.** §3.2's example is a Hugging
    Face LoRA repo; a checked-in example that referenced one would make `hackathon-eval validate`
    depend on the network, and the promised failure is a readable `MODEL_PATH_NOT_FOUND`. Field order
    and types follow §3.2.
11. **`run-all` skips `submissions/_*` directories**: `_template` is a template, not a team, and
    evaluating it would add a spurious failed row to every batch.
12. **The leaderboard recomputes the composite** from the stored metrics, the canonical
    `baseline.json` and the current `challenge.yaml`. Freezing the config and regenerating is the
    authoritative ranking; the per-run score stays in `result.json` for audit.
13. **The baseline must come from the same GPU and session.** A missing baseline, a different
    `gpu_name`, or a different `boot_id` stops `run` and `run-all` with an explanation.
14. **`p95_latency_sec` is nearest-rank.** The spec does not specify an interpolation method and
    nearest-rank is deterministic.
15. **Each LiveBench category has a 3600 s subprocess bound** (`DEFAULT_CATEGORY_TIMEOUT_SEC`), which
    is what makes `EVAL_TIMEOUT` reachable at all. It is one constant.
16. **`make demo` fabricates the LiveBench score** because `inspect_evals` is optional and the demo
    must run without a GPU; affected records say `livebench_source: "fixture"`. The judging path
    writes `"inspect"`.
