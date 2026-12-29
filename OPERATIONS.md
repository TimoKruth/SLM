# Local research operations

Run on a trusted, single-user Apple Silicon workstation. Keep the checkout and
its local artifacts private to that account. The dashboard and owned Ollama
service use loopback without multi-user authentication. Do not expose them
through a tunnel, reverse proxy or shared server.

## Paired arithmetic diagnostic

The [protocol](reports/arithmetic-2026-12-29/PROTOCOL.md) tests whether the
model changes its answer correctly after one quantity changes. On the
original workstation, verify the unused plans without loading a model.

```sh
run=runs/arithmetic-2026-12-29
digest=04de96be60ae7cbc748f0b135e4bd90cd5d206fad1bec4593fb02d7507ad6144
.venv/bin/python -m arithmetic.campaign check --run "$run" --plan-sha256 "$digest"
```

The [preparation record](reports/arithmetic-2026-12-29/preparation.json)
lists all four plan hashes and two arithmetic controls. These controls are
scoring tests. They do not measure checkpoint performance.

For an authorized one-shot start on mains power, with PowerWatch running,
Ollama closed and the GPU free, use the same run and digest variables.

```sh
.venv/bin/python -m arithmetic.campaign start --run "$run" --plan-sha256 "$digest" --budget-seconds 600
```

The combined deadline includes all four phases. A STOP file at the top
of the run interrupts the active child and closes the attempt. Each child
also honors its own STOP. Never start a child separately. After successful
completion, replay the journals with the following read-only command.

```sh
.venv/bin/python -m arithmetic.campaign audit --run "$run" --plan-sha256 "$digest"
```

The generic runner preserves each prompt unchanged and records external
grading. Only the paired audit computes scores. The audit checks the full
suite, plans, model inputs, monitoring, deadlines, row order and journal
digests before reporting aggregate results.

## Instruction wording study

The [wording protocol](reports/wording-2026-12-29/PROTOCOL.md) reuses the A
and B control checkpoints from the December screen. Keep both local run
directories intact. On the original workstation, audit the completed run
without training, inference or changes to Ollama.

```sh
.venv/bin/python -m tools.wording_report \
  --run runs/wording-2026-12-29-final \
  --plan-sha256 e06a6f8e7613ac16e94c6a39e55910bf74a4a805ef2600e46c4abe76ab809391
```

The [preparation record](reports/wording-2026-12-29/preparation.json)
contains the independently recorded plan digest. The audit checks the
frozen plans, phase metadata, measured window, checkpoint, all updates
and answer journals. It emits aggregate JSON only. PowerWatch history is
local and subject to retention. No replay of model generation is needed.
A missing or stopped phase invalidates the comparison.

## December training screen

The [matched experiment](reports/screen-2026-12-29/REPORT.md) is complete.
Its [protocol](reports/screen-2026-12-29/PROTOCOL.md) includes the exact
read-only audit command. The D checkpoint is the last file produced by the
screen and has no priority over the other arms. All four checkpoints are
evaluation-only. Keep local chat on the configured Fresh47 default.

All 337 frozen Fresh47 inputs still match. The historical Qwen check
continues to flag the local Ollama executable. An update after the
December pilot also changed that pilot's executable digest. The
[offline answer replay](reports/prompt-study-2026-12-28/PROTOCOL.md)
checks published journals without loading Ollama. A new live comparison
needs new metadata, plans and an explicitly budgeted start.

## Before a change

1. Run `make setup` and `make check`. Fix failures before publishing.
2. On the original workstation, run `make check-local`. This includes the two
   corpus tests, dashboard tests, a comparison with the final model evidence
   and every historical file hash at its original path. It exits nonzero on
   any drift, including upgrades to external software. The [December record](plans/evaluation-readiness-2026-12-28/README.md)
   documents the known Ollama change.
3. Preserve frozen files, stopped runs and historical plan hashes. Add new code
   outside frozen modules. For an exact historical reproduction, recover the
   matching environment separately. Never silently replace the recorded hashes.

## Prepare and inspect

Use the [preparation commands](BENCHMARK_SETTINGS.md) with a new directory.
Record the printed plan digest separately from that directory. The plan binds
the suite, profile, evaluator, numerical code, monitoring defaults, lockfile,
model inventory and per-source counts. Inspection rebuilds those fields and
checks the files without importing MLX or starting inference.

```sh
.venv/bin/python -m benchmark_eval.inspect \
  --run "$RUN" --plan-sha256 "$PLAN_SHA256" --verify-model-blobs
```

Set `RUN` and `PLAN_SHA256` to the chosen directory and its previously recorded
digest. Exit 0 means matching inputs and an unused directory. Exit 1 indicates
a mismatch or previous use. Exit 2 indicates unreadable or malformed inputs.
Without `--verify-model-blobs`, inspection explicitly counts unchecked Ollama
blobs. An SLM checkpoint is always checked. Earlier plan versions are retained
for reference and require fresh preparation before use.

## Admit and supervise

An explicit decision to start the exact plan and a whole-run budget in seconds
are required. Use only the [monitored evaluation launcher](BENCHMARK_SETTINGS.md)
or, for separately approved training, the [training workflow](FRESH_47_TRAINING.md).
Keep light monitoring and PowerWatch enabled. Never run a worker directly.

At evaluation admission the controller checks AC power, PowerWatch freshness,
competing workloads, available memory and the shared GPU lease. It rebuilds
the plan and hashes all model blobs before inference. On first use the Ollama
backend checks tag, manifest digest, metadata and allocated context. These
checks can still reject the run after CPU preparation succeeds.

Read `status.json` for the controller phase, heartbeat, fixed deadline and
number of durable records. Long generations refresh the heartbeat every
30 seconds. A heartbeat alone does not demonstrate token progress. Check
available storage before a long run. Generated answers and thought channels
can be large and are private. The controller syncs each response before
advancing the count. The wall budget covers preflight, generation, grading,
persistence and cleanup. The task timer covers generation.

## Stop and investigate

To cancel an active configurable evaluation, create `STOP` in that run's
directory or interrupt its foreground controller. The watchdog cancels owned
processes. Check terminal status and that owned processes exited. Preserve
`STOP`, authorization, logs, status, summaries and the response journal.
Do not delete the lease file, kill unrelated workloads or reuse a run directory.

If the process or disk failed before terminal reporting, treat all results as
unverified. Save the original directory before investigating. Never edit a
truncated line into a valid answer. For training recovery, verify a complete
checkpoint including sampler and optimizer state and obtain an explicit
budget-correct continuation decision. A new evaluation needs a new plan and
authorization. There is no automatic replay.

## Verify completed or partial evidence

For version 2 evaluations use the original checkout and artifacts.

```sh
.venv/bin/python -m benchmark_eval.audit --run "$RUN" --plan-sha256 "$PLAN_SHA256"
```

The audit checks the recorded time window, task order, IDs, response digest,
grades, terminal state, summary and Markdown report. It reads one response at
a time and prints aggregate counts. It does not initialize a model, rehash
Ollama blobs, or write new evidence.

| Exit | Interpretation |
| --- | --- |
| 0 | Consistent terminal evidence with full generation coverage |
| 1 | Consistent partial evidence or unsupported contexts |
| 2 | Missing, stale, malformed or conflicting evidence |

Full generation coverage can include cutoffs and externally ungraded items.
Review both separately. Family rows pool item counts and can be dominated by
larger sources. No official index is computed. Digests detect accidental
changes when compared with trusted records. They do not authenticate the
operator or protect against coordinated rewriting of all local evidence.

Publish only reviewed aggregates. Keep logs, prompts, model output, local
backups and weights outside Git. For software rollback, use the previous
reviewed commit in a separate clean checkout and its locked environment.
Preserve existing run directories and inspect each plan against its matching
code before drawing conclusions.
