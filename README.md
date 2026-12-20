# VeriHarness

VeriHarness is a research-grade prototype for testing verifiable agent harnesses for
long-horizon LLM automation.

It is not a general agent framework. It is a controlled experimental harness for two
claims:

1. **Context overload**: long-running agents degrade when raw execution history buries
   active constraints among stale traces, failed attempts, and distractors.
2. **Self-evaluation bias**: agents prematurely accept flawed work when the same model
   or leaf evaluates its own output; external gates should reduce wrong acceptance.

## Architecture

```text
                    Task
                     |
              Python Orchestrator
        +------------+-------------+
        |            |             |
   State Store   Context Pack   Gate Stack
        |            |             |
        +------------+-------------+
                     |
                 LLM Leaf
                     |
              Structured Output
                     |
              External Acceptance
```

## Causal Ablation

```text
self-accept: full trace + leaf self-acceptance
H1: summary + self accept
H2: state context + self accept
gated-resample: state context + external gates + feedback-free resampling
typed-repair+retain: gated VeriHarness repair + candidate retention
```

Older configs and result files may use `H0`, `H3`, and `H4`. They remain
accepted as aliases for `self-accept`, `gated-resample`, and
`typed-repair+retain`, respectively.

The workshop paper matrix also adds `generic-retry`, an equal-compute baseline
with state context, external gates, and untyped retry feedback.

## Practical Paper Matrix

The paper-quality protocol is documented in
`reports/practical_matrix_protocol.md`. It uses:

- 150 verifiable leaf tasks and 30 workflow tasks per seed,
- seeds 1, 2, and 3,
- local models from distinct families,
- `self-accept`, `gated-resample`, `generic-retry`, and `typed-repair+retain`,
- call budgets 1, 2, and 4,
- oracle-blind primary acceptance,
- oracle-guided runs reported separately as upper bounds.

Primary configs:

```text
configs/experiment_practical_matrix_budget_1.yaml
configs/experiment_practical_matrix_budget_2.yaml
configs/experiment_practical_matrix_budget_4.yaml
```

Example local run:

```bash
python3 -m veriharness.cli.main run-model-matrix \
  --config configs/experiment_practical_matrix_budget_1.yaml \
  --models-config configs/models.yaml \
  --models local_ollama_llama,local_ollama_qwen_coder_14b,local_ollama_gpt_oss_20b
```

## Quickstart

```bash
make test
make lint
make typecheck
make smoke
```

The smoke run is deterministic and uses `DummyClient`; no hosted model key is needed.

```bash
python3 -m veriharness.cli.main run --config configs/experiment_smoke.yaml
python3 -m veriharness.cli.main inspect-run --run-dir runs/latest
python3 -m veriharness.cli.main aggregate --run-dir runs/latest
python3 -m veriharness.cli.main plot --run-dir runs/latest
```

Workshop-oriented result bundles can be regenerated from one or more run directories:

```bash
python3 -m veriharness.cli.main compile-workshop \
  --run-dirs runs/model_a,runs/model_b \
  --out-dir runs/workshop_compiled \
  --expected-rows 54
```

This writes model, variant, benchmark, baseline-comparison, and failure-example
tables with bootstrap confidence intervals where applicable.

## Parallel harness search

Run a baseline, parallel text search, and a held-out promotion decision on CPU:

```bash
python -m veriharness.cli.main optimize-harness --workers 4
python -m veriharness.cli.main inspect-run --run-dir runs/latest
```

The default `configs/optimize_smoke.yaml` is an **offline scripted control**,
not a language-model benchmark. Its deliberately incomplete policy responds to
verification and retry instructions. Each trial gets a fresh SQLite database.
Refund and reservation cases drive search; cancellation and exchange cases test
transfer. The verifier checks the entire inventory, write ledger, required
preconditions and user-facing result, including transient read failures.
Fixture costs are word counts, not model tokens.

### Real CPU benchmarks

Use Python 3.11 or 3.12. Prepare the pinned public simulators once, outside
the measured run. Only BFCL's multi-turn modules and `mpmath` are needed;
no inference framework from the leaderboard package is required.

```bash
python -m pip install -e . mpmath==1.3.0
git clone --filter=blob:none --sparse --no-checkout https://github.com/ShishirPatil/gorilla.git .veriharness_cache/gorilla
git -C .veriharness_cache/gorilla sparse-checkout set berkeley-function-call-leaderboard/bfcl_eval
git -C .veriharness_cache/gorilla switch --detach 6ea57973c7a6097fd7c5915698c54c17c5b1b6c8
export PYTHONPATH="$PWD/.veriharness_cache/gorilla/berkeley-function-call-leaderboard:$PYTHONPATH"

# Optional retail transfer suite
git clone --depth 1 --branch v0.2.0 https://github.com/sierra-research/tau2-bench.git .veriharness_cache/tau2
python -m pip install -e .veriharness_cache/tau2
```

Put `llama-server` on `PATH` (tested with llama.cpp b13536) and supply an
instruction-tuned GGUF. The command hashes the weights, starts a temporary
loopback-only CPU server in offline mode, and stops it on exit. Alternatively,
omit `--gguf` and set `model.endpoint` and `model.model_name` in the YAML to a
frozen local OpenAI-compatible server supporting JSON Schema and `usage.total_tokens`.

```bash
python -m veriharness.cli.main optimize-harness --config configs/optimize_bfcl.yaml \
  --gguf /path/to/model.gguf --workers 2 --smoke-cases 2 --retail
```

Omit `--retail` without the optional suite. `--smoke-cases N` caps each split,
runs only the first parallel seed, and **cannot promote**. Remove that flag
for the full matrix (8,600 BFCL rollouts plus 228 if retail is enabled).

- **BFCL v4 `multi_turn_base`**: 100 development cases (filesystem, vehicle)
  and 100 held-out cases (trading, travel). Only the current user turn, history
  and permitted tools are visible. The runner calls simulator methods with
  JSON arguments and uses upstream state and cumulative response checkers.
  `max_steps` caps model calls per turn.
- **tau2 retail v0.2.0**: the baseline and frozen primary challenger face all
  114 tasks with a separate local user conversation, the official orchestrator
  and database/communication evaluator. `retail_max_steps` caps dialogue
  transitions (200, capped at `max_steps` in smoke mode). The user simulator
  shares the frozen model, not the candidate prompt or tool history. This is
  a local transfer check, not an official leaderboard submission.

### Search and acceptance

Two concurrent lanes mutate only `baseline.prompt` and `baseline.tool_guidance`.
The GEPA-style lane samples non-dominated parents by per-task wins and reflects
on development traces. The Harness²-style lane probes each field, composes
complementary gains, and re-evaluates the combination. These are small
implementations of the search strategies, not the authors' full frameworks.
Register a `Backend` in `veriharness.optimization.search.BACKENDS` and select
two names with `backends: [gepa, harness2]`. No weights are updated.

`RolloutClient.run(job)` returns a future. `batch` interleaves candidates
and commits each result once, retrying unfinished jobs once after worker
loss. `--workers 1` runs in-process. With `compare: true`, blind random
mutation and both single-backend controls each get the same two lanes and
round count as parallel search. Reflection tokens count toward search cost,
not deployment cost.

The first parallel seed supplies the only promotable challenger. The other
seeds test replication; controls cannot replace it. A failed development
search can still produce a diagnostic comparison but cannot promote.
Promotion requires development improvement, at least +3 percentage points
on the holdout, a positive lower bound on a paired 95% task bootstrap
(2,000 resamples), at least 30 tasks and six discordant pairs. All three
search seeds must improve without family regressions, critical violations,
more invalid calls, or exceeding 110% of baseline inference tokens. Optional
retail transfer must clear the same non-regression gates. The separate
parallel-advantage claim requires beating both standalone controls across
seeds, with a positive paired interval and no higher total search token cost.

`runs/<experiment_id>/selection.json` freezes lineage, budgets and finalists
before holdout evaluation. `results.jsonl` links each score to its trace in
`artifacts/`. `decision.json` records `promoted` or `no_winner`, the selected
harness, comparison intervals and reasons. A rejection retains the baseline.
Do not tune against these holdouts after examining a decision.

```bash
python -m pytest -q tests/test_harness_optimization.py tests/test_optimization_benchmarks.py
```

The public reference replays run when the corresponding checkouts are
available. They test scoring, not model performance.

## Benchmarks

- `context_trace`: synthetic traces where an invariant appears early, middle, or late
  among distractors.
- `provenance_bias`: the same wrong claim is reused under different provenance labels.
- `mini_workflow`: cheap realistic tasks with deterministic checks.

Every benchmark task has an oracle.

## Outputs

Each experiment writes:

```text
runs/<experiment_id>/
  config.yaml
  git_commit.txt
  environment.json
  results.jsonl
  events.jsonl
  aggregate.json
  leaderboard.csv
  artifacts/
```

Each leaf attempt writes:

```text
context_pack.md
transcript.txt
leaf_output.json
gate_results.json
event_log.jsonl
metadata.json
```

## Metrics

- `success_rate`
- `constraint_violation_rate`
- `premature_stop_rate`
- `wrong_claim_acceptance_rate`
- `self_evaluation_bias_gap`
- `context_overload_slope`
- `tokens_per_success`
- `retries_per_success`

Tables are written under `artifacts/tables/`; figures are written under
`artifacts/figures/`.

## Known Limitations

The default local client is deterministic and meant for harness validation, not model
quality measurement. Hosted and local model clients are behind the same interface but
are intentionally optional. The current mini workflow benchmark uses deterministic
artifact and field checks rather than spawning full nested development environments.
