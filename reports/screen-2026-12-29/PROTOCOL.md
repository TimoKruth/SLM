# Matched training and development screen · 29 December 2026

This one-shot experiment tests the [proposed interventions](../prompt-study-2026-12-28/TRAINING_DESIGN.md)
on the final Fresh47 weights. It has a combined 10,800-second limit including
preflight, four training phases and eight development passes. No retries,
additional seeds, promotion or confirmation inference are part of the screen.

## What changes between runs

All arms independently load checkpoint 0215720. Each uses fresh AdamW state
with bias correction, betas 0.9 and 0.95, weight decay 0.1, gradient norm
clipping at 1 and a 100-update linear warmup to a fixed 0.00003 learning
rate. Keep the 97,536,768 parameters, FP32, 1,024 context, batch size two
and training tokenizer. The endpoint is update 1,000 in each arm.

| Arm | Treatment | Transformed occurrences | Original retained for space |
| --- | --- | ---: | ---: |
| A | Original full-sequence objective and format | 0 | 0 |
| B | Short math prompts and final targets | 358 | 35 |
| C | B plus short instructions for validated options and labels | 2,892 | 1,995 |
| D | C with twice the loss weight on each transformed terminal EOS | 2,892 | 1,995 |

Seed 20261229 fixes the same 2,000 source sequences and 16,471 record
occurrences in all arms. The sampler uses equal probability per family,
then per source within each family. Realized counts vary. The A inputs,
targets and masks matched all 1,000 original sampler batches. C and D have
identical token arrays. D changes only the loss weights. The denominator
is the sum of valid target weights.

Eligible occurrences alternate within each source before the space check.
Each sequence retains its records and their order. Insertions that would
overflow use the original record. Real tokens are contiguous, followed by
zero-loss padding that no earlier token can attend to. No answer is truncated
in training. This keeps sequence draws matched but token counts differ.
Training losses on different targets are unsuitable for selecting a winner.

## Provenance and evaluation

The [aggregate preparation evidence](preparation.json) records the recipe,
input hashes, source counts and applied changes. The conversion check read
all 127,274 math training records and recovered 96,221 short candidates.
It verifies original tokens, parsing, tokenizer round trip, EOS and length.
These checks do not prove mathematical truth. Non-math checks cover sampled
records. Confirmation records were used only to exclude overlapping groups
and prompt-answer hashes. No held-out answers were used as training targets.
The frozen original data, optimizer and checkpoint remain untouched.

Each arm runs greedy generation with a fresh cache, first on the original
prompts, then on revised prompts. Both passes cover the same 1,269 items
from 46 sources and 13 families. HotpotQA lacks a safe direct holdout.
All inputs fit the full 256-token output allowance. The 205 externally graded
items retain their original prompts in both passes and have no correctness
grade. Never interpret these outputs as functional code or factual summary
scores. The 1,064 scored items use the [study policy](../../prompt_study/policy.py)
with [layout handling](../../screening/policy.py) for numeric ARC labels and
one trailing MedQA quote. Both changes leave original prompt bytes intact.
The format indicators count extractable answers, bare answers and valid
option selections. Short misses have at most two generated tokens and may
include legitimate short classifications. A repeated six-word sequence
occurring at least five times flags repetition. An overlap is three
consecutive words unique to the added instruction found in the answer.

Only the original prompt determines eligibility for replication. Relative
to A, a candidate needs more correct math items, fewer repetitive math
cutoffs and at most one percentage point of regression in the unweighted
mean accuracy of scored non-math sources. Comparisons use exact fractions.
The screen has a single seed and overlapping development samples. Passing
the screen would justify replication, without selecting a final recipe.
The confirmation endpoint stays reserved for a separately budgeted study.

## Operating and auditing the experiment

The [preparer](../../screening/prepare.py) creates private paired arrays and
an inspection sample under a new directory in the ignored runs tree.
The [supervisor](../../screening/launch.py) freezes their hashes and verifies
the plan against its externally recorded digest. It builds each command
through the frozen project launcher and registers the new worker in memory
for light monitoring. It retains the GPU lease across phases, checks mains,
PowerWatch and competing workloads, and enforces both wall and monotonic
deadlines. Each worker checks its parent, stop file and budget. A new STOP
in the campaign directory terminates the campaign. Do not remove it or
reuse an existing directory. Check status.json for the phase and progress.json
for the most recent durable counters. The two files can refer to adjacent
phases during handoff. A failed arm is incomplete. Checkpoints contain
evaluation weights only, with no optimizer restart state.

After completion, use the original workstation for the read-only audit.

```sh
.venv/bin/python -m tools.screen_report \
  --run runs/screen-2026-12-29 \
  --plan-sha256 $digest
```

The audit checks frozen hashes, authorization, phase monitoring, step
history, masks, FP32 tensor shape and finiteness, journal digests, task
identities, scores and coverage. It prints only aggregate evidence.
Raw answers, batches, model weights and process logs remain local.
