# Development

Use Apple Silicon macOS, uv, Make and Node.js 20 or newer. From a clean
checkout, run the same checks as CI.

```sh
make setup
make check
```

The Python 3.12 environment comes from the original frozen lockfile. The
read-only doctor walks the active dependency markers, checks installed
versions, verifies both plan digests and remaps the 47 frozen project inputs
to the checkout. Ruff runs via a pinned uvx environment. Its scope in
`ruff.toml` excludes frozen code. Run `make lint` or `make test` individually
to isolate failures. No Make target starts a real campaign.

Pytest selects the MLX CPU device before collecting tests. Numerical tests create
tiny synthetic models in temporary directories. Backend lifecycle tests use
mocks and short-lived Python subprocesses. They do not start a training campaign,
load the saved 97M checkpoint, or start Ollama.

Some checks require private local files, including the paired training batches
from the December screen. They are skipped by default. Include them on the
original workstation with the following command.

```sh
.venv/bin/python -m pytest -q --with-local-data
```

The local inventory test calls the latest retirement chain once and verifies
each earlier inventory as it returns. Keep the order and expected counts in
`tests/test_retired_chain.py` current when extending the chain. Practice
pairing and external matched questions are separate checks. No inventory
is cached between runs.

For a full workstation check, `make check-local` also verifies the final
checkpoint, the separate Qwen worktree and the installed Ollama executable.
It requires the signed Ollama 0.40.26 binary pinned by both completed
30 December Qwen runs. It still checks the September plans and reports the
older executable mismatch under `frozen_inputs`. Only that specific path
and verified December digest can pass with `historical_inputs_exact: false`.
All other differences fail. See [operations](OPERATIONS.md#ollama-executable-checks).

Use `make check-ollama` for the December binary check without the private
corpus scan. Use `make check-historical` or `tools.doctor --local` without
`--current-ollama` to require every original September hash.

Each plan in the doctor output reports checked, matched and skipped
inputs separately. Skipped files are outside the chosen check. Only
matched files passed verification. Failures distinguish changed bytes
(with both SHA256 digests), missing, unreadable, symlink and other
non-regular files. An individual failure leaves the remaining checks
running and still produces a nonzero exit. Preserve the published
plan even if the installed Ollama executable has changed.

For a focused evaluation-runner change:

```sh
.venv/bin/python -m pytest -q tests/benchmark_eval
```

## Where changes belong

- `benchmark_eval/`: current configurable evaluation preparation, task contracts,
  backends, monitored runner, aggregate reporting and read-only inspection and audit.
- `slm/artifacts.py` and `slm/chat.py` validate local checkpoints and provide terminal chat.
- `training_dashboard/`: read-only display of campaign progress.
- `tests/`: synthetic regression tests; raw benchmark records remain local.
- `prompt_study/`, `screening/` and `wording/` implement the December protocols.
  The studies pin these directories, including their Python file inventories.
  Keep them unchanged for audits. The [screen audit](tools/screen_report.py)
  is itself a frozen input to the [wording study](reports/wording-2026-12-29/PROTOCOL.md).
  Its [replay command](OPERATIONS.md#instruction-wording-study) requires the
  original workstation artifacts.

Read `AGENTS.md` before changing training, scoring, monitoring or data preparation.
Historical plans pin hundreds of files by SHA256. Preserve those exact bytes;
new behavior should use a separate module when a dependency is frozen. In
particular, do not rewrite `pyproject.toml`, `run_slm.py`, numerical code or old
scorers merely to modernize their formatting.

## Prepared evaluation snapshots

Version 2 plans are required for new evaluations. Preparation is CPU-only and does not authorize inference. Use a new output
directory each time; changing a pinned dependency makes an existing snapshot
stale. Inspect it with:

```sh
.venv/bin/python -m benchmark_eval.inspect \
  --run runs/new-slm-evaluation --plan-sha256 EXPECTED_PLAN_HASH
```

The JSON output lists all mismatches or unreadable inputs. Exit code 0 means the
checked inputs match and the run has no prior-start/STOP markers; 1 means a stale
or used snapshot; 2 means the plan cannot be read or parsed. This does not check
live power, resources, GPU ownership or model compatibility. Ollama blob hashing
is optional here (`--verify-model-blobs`) and mandatory at actual start; the output
explicitly counts unchecked blobs. SLM checkpoint bytes are ordinary pinned
inputs and are always hashed.

Only an explicitly approved start and whole-run budget permit evaluation through
`benchmark_eval.launch`. Cancellation, power loss and deadlines stop owned
processes, retain completed responses, and prohibit automatic retries or budget
resets. In-flight cancelled answers are not graded. Generation's per-task timer
ends when its response is accepted; grading, persistence and cleanup still count
against the fixed whole-run deadline.

Do not commit datasets, model weights, generated responses, local process logs or
private benchmark content. Publish only curated aggregate evidence. Mocked tests
and successful plan checks establish software behavior, not model quality or
official benchmark comparability.

## Check frozen inputs before editing

The [December input index](research/pinned-inputs-2026-12-31.json)
contains the public portion of the eleven completed CPU studies and
the interrupted position attempt. Each group lists the studies that
pin its files. Look up a path before changing code or a protocol.

```sh
python3 -S -m tools.day_inputs --owners fastcycle/try_joint.py
python3 -S -m tools.day_inputs
```

The second command checks 306 files and detects added Python modules
in the seven directories enumerated by the historical launcher.
`make check-evidence` includes it. On the original workstation
`python3 -S -m tools.day_inputs --local` also verifies each private plan
digest and reconstructs the public index without opening the datasets
or model files. It runs in `make check-local`. Neither command verifies
the private weights or outputs. Use the study replays for those.

An unlisted path may be frozen by another campaign. Keep pinned bytes
intact and implement new behavior separately. Do not regenerate the
published index to accept changes to historical files.

Use [the audit procedure](OPERATIONS.md#verify-completed-or-partial-evidence)
to verify terminal results with the original plan digest. Tests use miniature
checkpoints and a synthetic backend through the actual light monitoring hook.

## Experiment log

`make check-evidence` runs the public verifiers using the Python standard
library. It is included in both Make check targets and in CI. The
31 December verifier checks that completed CPU studies point to the
right run and report, the registered times match their aggregates
to the second, the full budgets were available and execution windows
do not overlap. It skips studies with no published aggregate. Use
`python3 -S -m tools.day_evidence all` for this subset. A separate
`python3 -S -m tools.position_receipt` check covers the interrupted
attempt without converting partial progress into a result. Record the
actual start time when closing an experiment. If preparation order
differed from execution order, move its complete entry into chronological
order without removing any prior result.

The [chronology](EXPERIMENTS.md) is mandatory for every model, data,
sampling, scoring, prompt, routing and performance experiment. Record
negative results, incomplete trials and abandoned plans. Ordinary code
maintenance with no research claim stays in Git history.

### Register before running

1. Give the experiment a stable lowercase ID. Add a dated protocol under
   `reports/` or `plans/`, using a name such as `PROTOCOL.md`. Specify the
   hypothesis, control, intervention, model and code revisions, data and
   exclusions, seeds, exposure, budget, primary metric, uncertainty
   method, stopping rule and decision criterion. Preserve a plan digest
   in the linked evidence when available.
2. Append a record to [research/experiments.json](research/experiments.json)
   in start-date order. Replace all example values below. Use local Central
   European time and only safe relative folder names. List each top-level
   run folder once under its owning study. Link all new protocols, study
   modules and evidence. Keep private data, outputs, keys and logs local.
3. Regenerate the chronology, verify registration and commit both files
   with the protocol before the first measured run. The registration check
   accepts a prepared plan but refuses local STOP, authorization, status
   or result markers in a proposed run, including nested stages. It also
   rejects a linked run folder. Reconcile the original entry and use a
   fresh ID and directory for an independent attempt. The check starts
   nothing. Authorization, timing, power and resource
   admission remain separate. Existing frozen launchers stay unchanged.

```json
{
  "id": "example-spacing",
  "when": "2027-01-02",
  "origin": "prospective",
  "scope": "recall",
  "status": "planned",
  "question": "Does spacing improve recall after a wording change?",
  "method": "Compare the same batches under two schedules with a frozen control.",
  "result": "Pending",
  "decision": "Pending",
  "evidence": ["reports/example-spacing/PROTOCOL.md"],
  "runs": ["example-spacing"]
}
```

```sh
python3 -S -m tools.experiment_log --write
python3 -S -m tools.experiment_log --ready example-spacing
make check-log
```

### Close every attempt

- Use `running` during execution. Only `planned` and `running` take
  `Pending` for both result and decision. Close with `completed`, `partial`,
  `failed`, `interrupted`, `cancelled`, `unstarted` or `prepared` for
  preparation-only work. Use the actual date and time range where known.
  Record why a trial stopped, what was recoverable and which comparisons
  cannot be made. A separately launched replacement gets its own ID.
- For completed or partial prospective studies, include a public results
  JSON under `reports/`. Link the dated report, protocol and supporting
  files. Give all arm scores and denominators, gains and losses, intervals,
  actual training cost, evaluation conditions, deviations and limitations
  in that evidence. Summarize the result and adoption decision in the
  register. State what the comparison changes about the next experiment.
- Use `post-hoc` for a new analysis of existing results, with links back to
  the source study and an empty run list when it has no new folder.
  Reserve `backfill` for historical reconstruction. A new measured trial
  always uses `prospective`. Preserve the original plan and prior outcomes.
  Document corrections with their reason in Git.
- Regenerate with `--write`, then run `make check-log` and, on the original
  workstation, `python3 -S -m tools.experiment_log --local`. Commit the
  register, generated chronology and public evidence together.

The public check runs in CI and in `make check`. It validates structure,
dates, IDs, links, generated text and coverage of visible files in
`plans/`, `reports/` and `fastcycle/study_*.py`. The workstation check
also finds campaign markers under `runs/`, excluding system telemetry,
and checks top-level terminal states. It cannot detect an undocumented
trial that left no markers. Neither check verifies scientific claims.
Use the [study audits](OPERATIONS.md) for numerical verification.

## Sharing question computation in choice ranking

The experimental [choice ranker](fastcycle/choice_prefix.py) accepts
one normal length-bounded batch of encoded options and returns both
orders in the original option coordinates. It shares only the first
P tokens of each question, where P is the shortest prefix length in
the batch. The remaining tokens keep their original positions and
causal masks. Each of the upper bidirectional blocks still sees the
entire question separately for each order. No state persists across
calls. Use the existing two-order vote and the caller's guard.

For B questions padded to width W, each lower block projects
B × (2W − P) positions instead of 2BW. The upper blocks are unchanged.
Extra attention calls, concatenation and data movement can outweigh
that saving. This is a count of positions, not a timing result.

Run `.venv/bin/python -m pytest -q tests/test_choice_prefix.py` for
the synthetic CPU checks. They use tiny FP32 networks and exercise
mixed lengths, the context boundary, ties, padding and cancellation.
They check logits with absolute tolerance 0.000002 and relative
tolerance 0.00001 and require the same forward, reverse and mean
choices. Tiny differences near a tie can still change a real decision.
The existing CLI and all measured scoring paths are unchanged. Before
any use in a reported run, register a separate comparison of score
differences, choices, peak memory and elapsed time on the intended
device and representation.

### Shared-answer matching audit

For the [switch study](reports/switch-2027-01-02/REPORT.md), run
`python3 -S -m tools.switch_evidence` to check the published totals and
advancement criteria. On the original workstation, use
`.venv/bin/python -m tools.switch_report` for CPU reconstruction from frozen
inputs. The local check also verifies the protected panel inventory with
`fastcycle.retired_switch`. Later inventories include this draw.

### Interrupted retention audit

Run `python3 -S -m tools.retention_evidence` to validate the
[interrupted study](reports/retention-2027-01-02/REPORT.md). With private
files, `.venv/bin/python -m tools.retention_report` checks the frozen
inventory, step journal, surviving saves and blind hashes on CPU. Keep
STOP in place. The interrupted path never loads prediction arrays, draws
a replacement cohort or grades an endpoint.

The [conditional study](reports/conditional-2027-01-02/REPORT.md) stopped
on loss of mains power before the first periodic save. Use
`python3 -S -m tools.conditional_evidence` for the public check and
`.venv/bin/python -m tools.conditional_report` for local CPU reconstruction
without grading. Neither command starts a campaign.

### Preflight for the next independent panel

Before preparing another study from the same natural choice frame, run
`python3 -S -m tools.remaining_groups`. The default combines the passage,
precision, retention and conditional inventories. Check a balanced quota with
`--per-source N` or unequal quotas with repeated flags such as
`--quota race=32 --quota medqa=8`. Supply `--receipt PATH` in chronological
order to check another sequence with the same one-question-per-group
contract. For fresh draws combine `fastcycle.retired_conditional.exclusions()`
and `fastcycle.retired_matched.exclusions()` on every sibling before sampling.
The calculation uses aggregate counts only. It assumes no previously
ineligible group is reintroduced. It can rule out a quota immediately.
The full sibling, stem, practice, diagnostic, external and body scans still
decide actual eligibility. Never relax those exclusions to fill a quota.

### Mixed precision throughput trial

`fastcycle.mixed_step.make_mixed_step` supports the joint model's causal
language loss and natural or matched choice losses. It casts the backbone
inside differentiation and returns FP32 logits. The original FP32 tensors
are restored before clipping and AdamW. Construct the steps after restoring
the optimizer. Keep evaluation and checkpoint files in FP32. The wrapper
only supports objectives that call `backbone(x)` or `rank(x, ends)`.

The passage study and all existing plans retain their original precision.
Tiny synthetic CPU tests cover gradients, optimizer updates, compiled
shapes and restoration on error. The [GPU trial](reports/precision-2027-01-02/REPORT.md)
missed its 10% threshold for both sizes. Keep FP32. Run
`python3 -S -m tools.train_precision_evidence` for public verification or
`.venv/bin/python -m tools.train_precision_report` locally to reconstruct
the panels, timings, input hashes, sampler states and decisions.

For the [passage study](reports/passage-2027-01-02/REPORT.md), run
`python3 -S -m tools.passage_evidence` to verify public totals and
`.venv/bin/python -m tools.passage_report` to replay the frozen local data,
intermediate snapshots, scheduling and terminal states. The original
64-per-source draw is exhausted.
