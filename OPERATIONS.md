# Local research operations

Run on a trusted, single-user Apple Silicon workstation. Keep the checkout and
its local artifacts private to that account. The dashboard and owned Ollama
service use loopback without multi-user authentication. Do not expose them
through a tunnel, reverse proxy or shared server.

## Paired arithmetic diagnostic

The [paired study](reports/arithmetic-2026-12-29/REPORT.md) is complete.
The [preparation record](reports/arithmetic-2026-12-29/preparation.json)
binds the study protocol, four model plans and the two scoring controls.
Keep the run directory and all frozen inputs intact. On the original
workstation, reproduce the primary and exploratory results without
loading models or changing Ollama.

```sh
run=runs/arithmetic-2026-12-29
digest=04de96be60ae7cbc748f0b135e4bd90cd5d206fad1bec4593fb02d7507ad6144
.venv/bin/python -m arithmetic.campaign audit --run "$run" --plan-sha256 "$digest"
.venv/bin/python -m tools.arithmetic_operands --run "$run" --plan-sha256 "$digest"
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

## Ollama executable checks

On the original workstation, `make check-ollama` verifies the installed
CLI in the Ollama app. It requires a regular executable at the original
path, the Apple code signature and signing identity, the 0.40.26 bundle
version and the exact binary hash from **both** 30 December Qwen
plans. The plans must match their published digests in the
[comparison evidence](reports/gap-2026-12-30/panel.json). The check
never executes Ollama or contacts a server. It cannot certify running
server health, model residency or resource availability.

The full `make check-local` uses that runtime and prints the September
comparison separately. A verified replacement is marked `verified_against`
beside both hashes. The historical count stays at 50 of 51 on the December
build. `make check-historical` still exits nonzero for any September
difference. For a future update, verify its provenance and prepare new
plans. Never edit frozen plans or accept an arbitrary installed hash.

## Before a change

1. Run `make setup` and `make check`. Fix failures before publishing.
2. On the original workstation, run `make check-local`. This includes private
   corpus tests, dashboard tests, a comparison with the final model evidence
   and every historical file hash at its original path. It applies the
   [December runtime check](#ollama-executable-checks) only to Ollama.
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

## Matched evidence training

The [grounding protocol](reports/grounding-2026-12-29/PROTOCOL.md) compares
two continuations from September with identical minibatches. Each includes
a pair of questions about one passage. Only the contrastive arm adds a loss
for preferring the swapped answers. All runs use the stock decoder. The
evaluation worker generates from prompts alone, then uses a separate scoring
pass to compare two possible assignments of the supplied answers. Keep
these metrics separate. The 224-passage diagnostic is development data.

On the originating Mac the following commands replay recorded results.
They require the private inputs and PowerWatch history. They never train,
generate responses or load model tensors into a runtime.

```sh
.venv/bin/python -m fastcycle.campaign audit --study study_grounding \
  --run runs/grounding-2026-12-29 \
  --plan-sha256 757a27e8a760e8d120c690404342c37e0f667fe2e28bb2663600833c4928727e
.venv/bin/python -m fastcycle.campaign audit --study study_grounding_eval \
  --run runs/grounding-eval-2026-12-29 \
  --plan-sha256 c296bd741d0b2561bf87fb27ed00c680cd6ac88bc9c7ca79b368ddaa4b418f28
```

For the separate exploratory comparison, run
`.venv/bin/python -m tools.grounding_diagnostic`. It checks the full audit
against the published aggregate before scoring the existing likelihoods
without the one-use constraint.

The second audit also checks the training evidence and replays all journal
scores. Check the paired wins and losses and the free-answer interval
before drawing conclusions. A better forced assignment score alone is
insufficient evidence for adopting a checkpoint.

## Transfer study and evaluation boundaries

The December pilot is retired. Its 52 items, including all 43 previously
scored questions, are excluded by source and ID from the transfer study's
development split. Use `fastcycle.study_exam.development()` for those 1,021
scored nonpilot records. Restrict changes to training and development data.
Do not recycle the September confirmation suite, the new challenge, its
paired variants or a different seed of its generator as fresh evidence.
For another independent claim, use new item families or independently
authored tasks, commit the protocol before inference, freeze the endpoint,
and keep the references separate until every blind journal is verified.

On the originating workstation, these read-only commands reconstruct
the train-only sample and replay the recorded comparison. They require
the private artifacts. Neither command starts a model or writes new results.

```sh
.venv/bin/python -m fastcycle.exam_lineage
.venv/bin/python -m fastcycle.exam_report
```

The report refuses incomplete journals, changed plans or mismatched keys.
The workers read user prompts from the private request file. The answer key
is in a separate private directory under the same user account. This is
a workflow boundary, not a sandbox against malicious workers. Keep seeds,
keys, weights, response journals and machine logs local. Protocols and
aggregate evidence belong in [the transfer report directory](reports/transfer-2026-12-29/).

## Local cycle checks

On the original Mac, the per-user LaunchAgent `com.local.slm.cycle-health`
runs at login and roughly once a minute while logged in. It executes isolated
copies of the standard-library readers. Reinstall after reader, checkout
location or interpreter changes. The private rolling file
`runs/system-resources/cycle-health.json` holds at most 120 active or transition
samples and 120 training observations. No model loads, network requests,
power changes, automatic starts, tuning or retries. Inspect locally with

```sh
.venv/bin/python tools/cycle_health.py --project .
launchctl print gui/$(id -u)/com.local.slm.cycle-health
```

Check the last execution time and exit code first. Use
`.venv/bin/python tools/install_cycle_health.py` to install or refresh,
and append `--remove` to unload and remove the agent and its script copies.
This leaves the private readings intact.

For supported multi-fit studies, the minute reader can also use up to
256 KiB from the current fit's local step journal. Starting at fit step
500 it compares the last 100 updates with the median rate of the three
preceding non-overlapping 100-update windows. These durations use the
worker's own timing scope. A slowdown above 20% raises an advisory
warning. Short or malformed histories yield no window. The reader saves
only rates, fit step and warning status from the journal. Last sampled
rates expire after 180 seconds and require a matching power mode, fit
and evaluation stage.

For December training workers, rates use differences in synchronized
progress counters. The reader starts a new baseline on a phase, run or
power-mode change. After three previous rates ending at step 100 or
later, it flags an interval more than 20% below their median. Check the
workload mix, AC mode, system-wide GPU load and thermal state before
attributing any change. Evaluation rates are items per second and can
vary considerably with output length. The reader also checks the two nested
reference runs under `runs/challenge-*/` and tracks transfer step rates when
no token counter is available. The reader records warnings locally.
It cannot catch every short phase. Use the per-run light monitor for those.
Missing PowerWatch readings remain unknown. The campaign supervisor
independently enforces admission, STOP, power and deadline rules.

## Replay the monitored short experiments

Run these read-only checks from the workstation. Each verifies the frozen
inputs, authorization, deadlines, monitoring, evidence hashes and results.
The files in `reports/` contain only aggregate evidence.

```sh
.venv/bin/python -m fastcycle.run audit --study recognition --run runs/recognition-2026-12-29 --plan-sha256 dccafb831e4ec561fa99f9623367bd8b80f8ee6b7ac2ff0cbe5d78edf5d39e01
.venv/bin/python -m fastcycle.run audit --study alignment --run runs/alignment-2026-12-29 --plan-sha256 574ea1fc743c00cb88e801705cadcf906d5d7385f474b6b72c7b796ff5ca69d8
```

The two subsequent experiments use separate frozen entry points. Replay
the selection and end-to-end passes with the following commands.

```sh
.venv/bin/python -m fastcycle.launch audit --run runs/selection-2026-12-29 --plan-sha256 446f6fb952f06518c90701c4117b0ec95fcb6e94863d13417e4c3f19baa78ce8
.venv/bin/python -m fastcycle.execute audit --study batched --run runs/batched-2026-12-29 --plan-sha256 94910d74497c70f7f83838cec4ee1d87703f733fdb91d4047c4a0ef0bf0d18b1
```

The current cycle reader also flags a missing or stale scheduled snapshot
after three minutes and records local swap-out activity when the raw
PowerWatch counter increases. The counter units are unspecified.

## Verify the assisted pilot

These commands replay saved evidence without loading a model or starting
inference. The first requires the four frozen training files for the local
index, the original question suites, September weights and pilot journals.
The second also uses the B development journal and F ranking scores.

```sh
.venv/bin/python -m fastcycle.campaign audit --study study_adapter --run runs/adapter-2026-12-29 --plan-sha256 39d514ea0e53dffd7ea0cca9c8e75f22ab838c24b8cc85bdc2c4286c8c712e0f | cmp - reports/adapter-2026-12-29/aggregate.json
.venv/bin/python -m fastcycle.route_replay | cmp - reports/adapter-2026-12-29/routing.json
```

Use the [report](reports/adapter-2026-12-29/REPORT.md) to distinguish
assisted system performance from neural predictions. The saved plan has
already been used. Keep its inputs unchanged.

## Overnight training and reference checks

The minute reader also follows the two reference lanes under
`runs/replication-*/`. For supported option, reader and joint training
plans it reports remaining updates and an estimate of the seconds left
after those updates. This uses the median of up to five recent sampling
intervals. At least three positive rates and a fresh heartbeat are required.
A projection of less than one minute of spare time triggers
`training_deadline_at_risk`. Estimates omit final serialization, verification
and subsequent evaluations. They never alter resource policies or deadlines.

The guarded supervisor performs one new complete scan when a macOS
`proc_cmdline` permission race interrupts the process listing. Persistent
failures still stop the campaign. The latest rolling snapshot of weights
and optimizer state is private recovery material. Its availability does
not authorize continuation, evaluation or substitution for an endpoint.

To replay the completed option study on the original workstation, use
the read-only audit. It checks both arms and their paired inputs.

```sh
.venv/bin/python -m fastcycle.supervised audit --study study_options_eval --run runs/options-eval-2026-12-30 --plan-sha256 474b120103b7f5bb33894c7a2e7f4c26d66c3b7ce2dcef6ea5dd2812eee37689 | cmp - reports/overnight-2026-12-30/options.json
```

The same reader now projects the two single-adapter training schedules.
It stops forecasting once the worker enters scoring. Every command below
checks saved records and produces aggregates only. Run these on the
original workstation from the repository root with the private files
intact. The replication command checks all six completed arms together.
Its digest identifies the locked participants. Keep the question groups
retired. No command grants permission for a fresh start.

```sh
set -o pipefail
out=reports/overnight-2026-12-30
.venv/bin/python -m fastcycle.replication_report --digest c249a5727f86d57b2b5a670439b10766f6397b789c7f1af3349721890b954e18 | cmp - "$out/replication.json"
.venv/bin/python -m fastcycle.supervised audit --study study_joint_eval --run runs/joint-eval-2026-12-30 --plan-sha256 4a4464bbb99cb6c73b1481762355be52594cf0c33cb08e23380e1ef3b009a9dc | cmp - "$out/joint.json"
.venv/bin/python -m fastcycle.supervised audit --study study_joint_speed --run runs/joint-speed-2026-12-30 --plan-sha256 531c314fa596a274613fab5e6a964c8eb8bf2a77653bf3cd8ba7762999690bae | cmp - "$out/speed.json"
.venv/bin/python -m fastcycle.supervised audit --study study_compact --run runs/compact-2026-12-30 --plan-sha256 1be7a27c113f2bca229c146129a15f0ec13632d3aa03094123fc11726be06cba | cmp - "$out/compact.json"
.venv/bin/python -m fastcycle.supervised audit --study study_fallback --run runs/fallback-2026-12-30 --plan-sha256 12761d52a91b725ac8d0423932ed9e8dc56bfb28a6abd1ba2ed9f390895e5f8d | cmp - "$out/fallback.json"
.venv/bin/python -m fastcycle.answer_alignment | cmp - "$out/answer-alignment.json"
```

The queue scheduling audit checks response equality, including length
stops, on both timing passes in each schedule.

```sh
.venv/bin/python -m fastcycle.supervised audit --study study_packed --run runs/packed-2026-12-30 --plan-sha256 d3ceb7653795c29372ae77a98095712dcdd17c4f6ca18913a956ca00449e5c92 | cmp - reports/overnight-2026-12-30/packed.json
```

For inference the monitor compares rates only within the same worker,
power mode, total item count, model configuration, section, precision
and scheduling method. It drops rates on unknown tags, a backward count,
a gap over three minutes or stale telemetry. Short passes can finish
before two comparable samples exist. Use the audited journals for those.

The consistency audit checks trained parameter boundaries, the optimizer
schedule, both answer orders and every changed development decision.

```sh
.venv/bin/python -m fastcycle.supervised audit --study study_consistency --run runs/consistency-2026-12-30 --plan-sha256 87e8a8f75958994430e03e360b1e6a8c1926686652571b0559336b4afd1838ca | cmp - reports/overnight-2026-12-30/consistency.json
```

## Verify the overnight reports together

Run `.venv/bin/python -m tools.overnight_evidence` to cross-check published
denominators, paired gains and losses, timing coverage and shared weights.
This requires no private data. It checks consistency only. The same check
runs during the CPU test suite.

On the original Mac, add `--replay` to re-create all eleven aggregate files
in memory and compare every byte with Git's working copy. This reads the
original data, local journals and model files. It repeats no training or
inference and writes no new evidence. Some audits take up to a minute.
It exits on the first mismatch. For just the final two studies use

```sh
.venv/bin/python -m fastcycle.supervised audit --study study_composition --run runs/composition-2026-12-30 --plan-sha256 af4e2338dcb156e02abd4b11a7f57f3cc9fb9269a7e6ea8d4d85026827cc7629 | cmp - reports/overnight-2026-12-30/composition.json
.venv/bin/python -m fastcycle.supervised audit --study study_blind --run runs/blind-2026-12-30 --plan-sha256 c4042d65447c02b6d57115d8fac7364236e04d2060af1fa07f95a3f68ff3cf5d | cmp - reports/overnight-2026-12-30/blind.json
```

## Verify the six-phase comparison

The public [study reports](reports/gap-2026-12-30/REPORT.md) contain only
aggregates and fingerprints. Check the selection rule, paired wins and
losses, training exposure, size comparisons, source breakdowns and panel
coverage with the standard environment.

```sh
.venv/bin/python -m tools.gap_evidence
```

On the original Mac, use the following read-only check for the four
saved reports. It hashes the original local inputs, checks the unmodified
journals, reconstructs the draw and recomputes the scores. Keep the
original PowerWatch samples available. No model is loaded and no prompts
are submitted to Ollama.

```sh
.venv/bin/python -m tools.gap_evidence --replay
```

The depth study alternated 100-update training blocks with evaluations.
The monitor only compares observations within the same block, size and
seed. A 64-question probe and a 1,021-question evaluation have distinct
counters. An empty rate on a transition is expected. Check the separate
worker progress file and the process when a scheduled sample is delayed.

The comparison used a single sealed draw. Its 216 groups are retired.
Use the request strings only for future exclusions. Do not copy prompts,
private draws, raw responses, weights or logs to the public repository.

## Verify the longer 197M campaign

The matched experiment uses the [longer training protocol](reports/long197-2026-12-30/PROTOCOL.md).
No earlier short-run endpoint continues training. The shared model supplies
the initial weights. The primary comparison holds updates and examples fixed.
The larger network takes more computation per step.

For a read-only check on the original Mac, use the project status reader.

```sh
.venv/bin/python .agents/skills/read-training-status/scripts/status.py \
  --project . --run "$PWD/runs/long197-2026-12-30" --resources
```

The cumulative step counter covers four 1,800-step fits. Each model starts
a new token counter. The final external stage processes two orderings for
each of 768 questions per model. The step counter and ordering counter
are independent. A recovery snapshot saves model and optimizer state but
confers no restart permission. The model weights in each arm directory
are research checkpoints with a joint backbone, reader and option head.
A regular September chat loader expects a different format.

The public consistency check reads aggregate reports only. Run the second
command on the original workstation to reconstruct training batches and
the external draw, verify weights, and replay the audited predictions.
It requires the original private files and PowerWatch history. Neither
command runs inference, loads model tensors or starts training.

```sh
.venv/bin/python -m tools.long_evidence
.venv/bin/python -m tools.long_evidence --replay
```

The second command regenerates the batches in a private temporary directory
and checks them byte for byte. It reads the pinned local Parquet file,
whose digest is in the sampler. Keep the entire private draw and raw
results out of Git. The held-out sample is spent after this comparison.

## Verify the three training comparisons

The [development protocol](reports/ablation-2026-12-30/PROTOCOL.md) uses
six fresh 98M fits and two saved 98M margin-loss controls. It reuses the
locked Fresh47 batches. External questions and confirmation are excluded.
The dashboard's step count is cumulative across all six fits, while
positions and targets reset at each model boundary. The rate monitor
separates fits and probe stages. A completed fit appears in the private
training journal only after its full development evaluation.

For a read-only progress check on the workstation, run

```sh
.venv/bin/python .agents/skills/read-training-status/scripts/status.py \
  --project . --run "$PWD/runs/ablation-2026-12-30" --resources
.venv/bin/python -m tools.cycle_health --project .
```

With the published aggregate, use the first command below for consistency
checks. The second requires the original private workstation artifacts.

```sh
.venv/bin/python -m tools.ablation_evidence
.venv/bin/python -m tools.ablation_evidence --replay
```

Replay verifies the plan, prior control hashes, batches, timing and
per-update records. It compares all final model tensors with the shared
start, checks that the frozen embedding and first eight blocks are
byte-identical for both Frozen fits, and recomputes paired results from
saved development answers. It reads no external answer keys and starts
no model. A recovery snapshot is excluded from evaluation.

## Diagnose training data, order and recall

The [eight-fit study](reports/learning-2026-12-30/PROTOCOL.md) compares
two schedules per treatment. Each order is reconstructed from recorded
training losses. A new counter starts per model for tokens and targets.
The cumulative step counter spans 25,600 updates. The 288-item recall
diagnostic contains 96 pairs of instructions on identical questions.
Keep the original and changed instruction scores separate.

The [factual adapter follow-up](reports/learning-2026-12-30/RECALL_PROTOCOL.md)
uses six separate 960-update fits and a parent control. The original
embedding and backbone remain frozen. Results apply only to a small
subset of original training data. The factual development total reuses
991 unchanged answers. The read-only status reader accepts either run.

```sh
.venv/bin/python .agents/skills/read-training-status/scripts/status.py \
  --project . --run "$PWD/runs/learning-2026-12-30" --resources
.venv/bin/python .agents/skills/read-training-status/scripts/status.py \
  --project . --run "$PWD/runs/recall-2026-12-30" --resources
```

The portable evidence checks run with Python 3.12 and no third-party
packages. The Ubuntu job can run even if a macOS runner is unavailable.
It checks aggregate consistency. The Apple Silicon job still checks the
locked environment, frozen sources, synthetic MLX tests and dashboard.

```sh
python3 -S -m tools.overnight_evidence
python3 -S -m tools.portable_evidence
```

For the December learning studies, run the following from the repository
root. The first three commands check the public aggregates without MLX.
The others require the original private workstation. Replay reads saved
outputs, recreates input schedules, checks endpoint tensors and compares
the audit output byte for byte. It does not run inference or training.

```sh
python3 -S -m tools.learning_evidence
python3 -S -m tools.recall_evidence
python3 -S -m tools.evening_evidence
.venv/bin/python -m tools.learning_evidence --replay
.venv/bin/python -m tools.recall_evidence --replay
.venv/bin/python -m tools.evening_evidence --replay
.venv/bin/python -m fastcycle.retired_panels
```

The [internal panel](reports/learning-2026-12-30/PANEL.md) is spent.
The exclusion check resolves all 997 prompts using original development
rows and the private question lists. It also checks earlier exclusions.
It neither needs nor reads the new panel's labels or model outputs.
For future samples also verify the new candidates against training and
confirmation partitions. Simple wording transformations do not create
fresh test questions.

The [cached training experiment](reports/learning-2026-12-30/CACHE.md)
is specific to a frozen prefix and repeatedly reused token sequences.
Never reuse the cache after changing any prefix weights, tokenization,
positions or training inputs. Its direct controls are implementation
comparisons on the same seeds.


The [filtering follow-up](reports/learning-2026-12-30/FILTER.md) added
two full fits. The evening verifier rebuilds Filter from the original
train reservoir in a temporary directory during private replay. It checks
the prior Raw and Clean batches concurrently, recomputes all four paired
contrasts and checks the supervised endpoints. The comparison on 997
groups remains independent of Filter selection. The extra Raw curriculum
was only prepared and is excluded from the published results.

For the post hoc queue diagnostic, compare the reconstructed aggregate
directly with the published bytes. It reads the original train reservoir,
the two frozen training tables per seed and ordinary development journals.

```sh
.venv/bin/python -m tools.queue_diagnostic | cmp - reports/learning-2026-12-30/queues.json
```

Before starting a new order-only comparison, check the two packed
training tables for the same seed. The command checks complete choice
batches, including labels, padded widths and option permutations, within
each 400-update window. It requires identical non-choice slots. It does
not verify optimizer settings, the parent checkpoint or the origin of
either input. Those checks remain separate.

```sh
.venv/bin/python -m tools.check_batch_order \
  --reference "$REFERENCE_NPZ" --candidate "$CANDIDATE_NPZ" --seed 30125001
```

## Verify factual acquisition and controlled sampling

The [acquisition protocol](reports/acquisition-2026-12-30/PROTOCOL.md)
compares spaced and clustered presentations of identical batches. The
minute reader resets its throughput history for each 384-step fit. After
step 250 it compares the latest 50 updates with three earlier windows of
50 updates each. Brief fits may finish between samples.

```sh
python3 -S -m tools.acquisition_evidence
.venv/bin/python -m tools.acquisition_evidence --replay
.venv/bin/python .agents/skills/read-training-status/scripts/status.py \
  --project . --run "$PWD/runs/acquisition-2026-12-30" --resources
```

The first command checks the published totals, exposure counts, paired
comparisons and timing without private data. Replay requires the original
workstation. It reselects the cohort, checks the frozen inputs, endpoint
hashes and journals, and reconstructs training batches from the recorded
row IDs and frames. It compares token and mask bytes with multiplicity
inside every matched 96-step window and checks the held-out token
prefixes. It also recomputes the exploratory counts. Neither command
starts a model. Keep the private cohort and all fit folders intact.

## Battery-aware experiments

The installed minute reader includes a `battery` section between runs.
It checks percentage change over up to five minutes and uses the last
90 seconds for mean battery flow and system GPU use. Negative watts mean
the battery is supplying power. The AC and charging indicators alone can
miss this. Run `.venv/bin/python tools/cycle_health.py --project .` to see
the latest reading. This only observes the system.

Workers opting into `fastcycle.power_budget` can use its stricter admission
rule and cooperative pacing. Require mains, normal thermals, at least
60% charge, nondeclining charge, mean flow of at least −2 W, system GPU
at most 25% and continuous recent data before starting. During work the
pacer yields four seconds in ten when battery flow falls below −5 W or
charge falls by two points. At 55% or below it rests until at least 60%.
At 45% or below, disconnected power, stale or incomplete telemetry or
serious thermal pressure, it stops. Rest consumes the original budget.
These checks supplement the supervisor's lease and resource checks.
They neither change macOS settings nor pause other applications. Legacy
workers keep their original, frozen behavior.

The minute reader also flags battery drain on AC between experiments.
To check the last eight hours, including periods when the project was
idle, run the following read-only query.

```sh
.venv/bin/python tools/cycle_health.py --project . --battery-minutes 480
```

The optional window accepts 1–1,440 minutes. It reports the first, last
and lowest observed charge with local timestamps, maximum charge, invalid
sample count and gaps longer than 45 seconds including both boundaries.
The window counts individual readings below −5 W on AC. The live warning
uses the 90-second average. Counts are observations, not elapsed minutes.
An empty window has no charge estimate. Readings cover the whole machine
and cannot establish which process drew power. Only the normal minute
check is saved, never the extended query.

`battery.blockers` lists all current barriers to starting, including
insufficient samples and a busy GPU. The warning
`battery_at_or_below_floor` stays visible at or below 45% even when
the adapter starts supplying enough power to recharge. An empty list
only clears the battery check. The separate campaign, resource and
authorization checks still apply.

### CPU campaigns on the 65 W supply

The [adapter CPU protocol](reports/binding-cpu-2026-12-31/PROTOCOL.md)
and [answer memory](reports/memory-2026-12-31/PROTOCOL.md) retain the
supervisor's AC, lease, memory, process and deadline checks. For these
workers specifically, `fastcycle.cpu_reserve` applies a 35% start and
resume threshold, 30% rest threshold and 25% stop threshold. Charge
trend, flow, thermal and coverage checks still apply. The actual worker
decision is in the private battery journal. System GPU activity can
reflect other users of the machine. The CPU policy does not stop or
reprioritize those applications.

When a recognized CPU campaign is active the minute reader shows
`reserve_policy=cpu` and uses these two lower thresholds for level
warnings. The nested `battery.admission` and `battery.blockers` fields
always describe the separate GPU policy. Idle warnings remain conservative.
A read-only check for the CPU reserve is available in the project environment.

```sh
.venv/bin/python -c 'from fastcycle.cpu_reserve import action,sample; import time; r=sample(time.time()); print(r,action(r,True))'
```

For binding runs, `fit_projection` uses the median elapsed time between
completed development journals once at least two full adapters have
finished. This includes training, reload and both evaluations, and
excludes the initial parent evaluation and final verification. The
reader checks timestamps without opening answers. It suppresses this
estimate during a recorded rest, on stale progress or missing journals.
An overlong active fit contributes zero remaining time for that fit,
so the estimate can be optimistic. The warning
`evaluation_deadline_at_risk` indicates less than a minute of estimated
margin. `projection` continues to refer only to remaining updates.
Neither estimate changes the deadline or initiates a run.

### Verify the 31 December studies

The public verifiers use Python's standard library. Run from the
repository root. The Make target includes earlier public studies.
Use the second command for just the completed 31 December CPU runs.
The commands check counts, contrasts, the research decision and the
recorded operating limits. They never start a model.

```sh
make check-evidence
python3 -S -m tools.day_evidence all
```

On the original workstation, append `--replay` to an individual
`tools.day_evidence` command and use `.venv/bin/python`. This checks
pinned inputs and reconstructs the public aggregate from private
journals and saved artifacts. For example, use the following command
to inspect the [external evidence study](reports/support-2026-12-31/REPORT.md).

```sh
.venv/bin/python -m tools.day_evidence support --replay
```

Private replay reads labels for the original audited comparison.
It does not rerun training or neural decoding. For exclusions alone,
use `.venv/bin/python -m fastcycle.retired_matched` and
`.venv/bin/python -m fastcycle.retired_panels`. These read request
text without scoring. The first covers all three external draws through
1 January 2027, the second covers the four retired internal panels. Also honor the
[failed specialist draw](reports/specialists-2026-12-31/REPORT.md)
and the additional spent cohorts in [the project guide](AGENTS.md).

The [stopped position attempt](reports/position-2026-12-31/REPORT.md)
has a progress record instead of a score. Use
`python3 -S -m tools.position_receipt` for its public checks or
`.venv/bin/python -m tools.position_receipt --replay` to verify the
private inventory and guard decisions. Keep both STOP files in place,
including the [unstarted packing study](reports/packing-2026-12-31/REPORT.md).

### Excluding practiced facts

For future independent comparisons, screen the complete candidate frame
before filtering or sampling individual questions. Supply every group
and visible prompt, including siblings that would otherwise be ineligible.
Apply the returned group exclusions in a second pass. Also screen any
newly rendered variants with `practice.matches(text)`.

```python
from fastcycle.retired_interleave import exclusions
from fastcycle.retired_matched import exclusions as external
from fastcycle.scratch_data import excluded

retired, practice = exclusions()
blocked = excluded(candidates, retired, external(), practice)
```

Pass complete records with group, prompt and answer fields. For question-only
frames use an empty answer. Keep a second iterator for the sampling pass.
For new variants, also check normalized prompts and passage bodies in
`retired` and 12-word sequences against `external()`.

The January inventories protect all 768 groups drawn for the natural-clue
study and the 3,616 groups from mixed supervision, including unused
alternatives, the extra training examples and development controls.
Run `.venv/bin/python -m fastcycle.retired_interleave` to verify them locally.
The practice filter also covers the three 192-record December cohorts,
including the changed-relation controls. It matches complete consecutive words inside
new wrappers or either slot of a paired question. Unicode normalization,
case folding and punctuation handling can reject some unrelated items.
A paraphrase with different words can escape detection. Keep prior split,
panel, external overlap and specialist restrictions in effect.

On the original Mac, `.venv/bin/python -m fastcycle.retired_practice`
verifies the three private cohort hashes and checks all 3,840 paired
prompt layouts with placeholder targets. The cohort files themselves
contain training answers. Only group identifiers, question variants and
the relation type are used. No response journal or scoring key is needed.

### Reading shared decoder progress

For shared author probes the worker reports completed **prompts**,
eight at a time. After every head has been saved, the minute reader's
`shared_probe` also reports how many answer sequences this represents
across the 24 or 48 heads. Independent decoder checks are counted
separately. These are execution counts, never numbers of correct answers.
The reader uses only progress metadata.

The estimate requires at least 192 prompts, covering two scheduled
integrity checks. It includes the cost of the checks and excludes final
audit time. It resets on changes to worker, phase, run or power mode,
counter regressions, intentional battery rests or gaps over 180 seconds.
If less than a minute of margin remains the monitor adds
`evaluation_deadline_at_risk`. The monitor cannot launch or extend a run.

For paired question studies, private replay additionally checks the
marker probabilities from the frozen embedding rows for A and B and
the two-column projection in each trained adapter. This calculation
uses NumPy in double precision after checking FP32 tensor bounds and
weight hashes. It allows up to 0.00001 absolute error and requires
exact agreement at the 90% routing threshold. A constant control is
checked against 50% per slot. This does not regenerate responses.

During a CPU rest, `last_progress_before_rest` preserves only the
last durable numeric counters. The active progress and rate history
are cleared. `cpu_resume_blockers` explains the current reserve
conditions, including discharge over 2 W or a falling five-minute
charge level. An empty list means the snapshot sees no remaining
reserve blocker. Only a fresh worker check can end a rest. Check
the deadline independently. A full battery can still be supplying
power while the AC adapter is attached.

### Battery discharge on limited AC power

The minute reader reports both the recent battery flow and a longer
`ac_trend_15m`, even when no campaign is active. Negative watts mean
the battery is supplying energy to the whole Mac. A power-source or
charging indicator alone cannot establish that the adapter is keeping
up. The `sustained_charge_loss_on_ac` warning means at least two
percentage points were lost over the window and mean flow was negative.
It can remain visible during a brief recovery. A resting worker also
shows its remaining budget and warns during the last minute.

For the requested history window the same fields appear under
`battery_window.ac_trend`. The reader uses trapezoidal integration
between actual sample times. It excludes time before the first or
after the last sample, and withholds the estimate for any invalid
sample, change away from AC, duplicate time or gap over 45 seconds
including the edges. This estimates net battery energy in Wh.
It cannot measure charger output or attribute consumption to the SLM.
Neither this warning nor the history window changes worker admission.

## Shared 98M and 351M training

The [January protocol](reports/tandem-2027-01-01/PROTOCOL.md) assigns synchronized training time to two in-memory models under one GPU lease. Each update goes to the model that has consumed less time. The larger model usually gets fewer updates. Each model samples its own language and choice batches. Routing and random initialization are different across tracks.

The existing minute monitor reports cumulative training seconds, percentage share, last saved step and the recent token rate per active second for each model. It flags a share above 52% once the combined time reaches two minutes. These figures exclude battery pauses, I/O and evaluation. Observe battery flow and level together. The machine can discharge while connected to mains.

```sh
.venv/bin/python -m tools.cycle_health --project . --battery-minutes 15
.venv/bin/python .agents/skills/read-training-status/scripts/status.py --project . --run "$PWD/runs/tandem-2027-01-01" --resources
```

A STOP in the campaign directory applies to both tracks. Never restart this attempt. After completion, run `.venv/bin/python -m tools.tandem_report` for the CPU audit. It checks the original plan, monitoring, power, recorded allocation, sampling streams, final states, optimizer moments, development batches and sealed scores. It cannot independently measure elapsed GPU time or reproduce a training gradient. A stopped or partial attempt gets no advancement decision.

For future independent draws use `fastcycle.retired_tandem.exclusions()`. It returns the internal group, prompt and passage sets, the practice filter and the new normalized choice stems. Apply these to all siblings before sampling and continue applying the separate `fastcycle.retired_matched.exclusions()` external filter. Do not treat the diagnostic loss batches as fresh tests.

## Pooled choice ranking and continuation

The [2 January study](reports/rival-2027-01-02/PROTOCOL.md) keeps the
tandem phase name for the existing per-track monitor. Select
`runs/rival-2027-01-02` explicitly. Progress and timing shares count new
work only. The 351M checkpoint numbers, optimizer steps, schedule and
private training ledger include the preceding 2,108 steps and 3,523,049
counted tokens. The 98M parent is the original joint checkpoint.

Use `.venv/bin/python -m tools.rival_report` for CPU replay only after
successful closure. The replay verifies the frozen inputs, reconstructs the
protected draws and schedules and checks the final states and sealed scores.
Never score an incomplete attempt. Preserve all earlier selection helpers.

For subsequent independent draws, use `fastcycle.retired_rival.exclusions()`
in place of `retired_tandem.exclusions()` and keep `retired_matched` for
external overlaps. Exclude groups, normalized prompts, passages, choice
stems and practice matches across all siblings. The combined inventory
includes the three seed-991 diagnostic draws, even records sampled but too
long to fit the remaining packed space. Reuse those fixed diagnostics only
as a monitoring signal.

## Empty-stem controls

The [2 January empty-stem experiment](reports/blank-2027-01-02/PROTOCOL.md)
uses the tandem phase monitor. Select `runs/blank-2027-01-02` explicitly.
The 351M checkpoint numbers include 3,162 previous updates. Training time
and reported throughput refer to this stage alone. The 98M model receives
a uniform target only on rows without the question. Primary predictions
always come from the full question.

After successful closure, `.venv/bin/python -m tools.blank_report`
reconstructs the draw, control scores, sampling streams and final optimizer
states on CPU. The empty controls are paired diagnostics, never extra
independent tasks. For subsequent draws use `fastcycle.retired_blank.exclusions()`
and `fastcycle.retired_matched.exclusions()`. The former includes the earlier
internal, practice and diagnostic exclusions. Block all siblings before
sampling and keep the two- and three-option specialist population excluded.
