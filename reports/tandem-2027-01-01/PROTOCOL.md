# Two model tracks on one GPU · 1 January 2027

Can we improve the 98M shared ranker while a much larger decoder learns the
47-source training distribution from scratch? This initial stage tests
progress within each track. The longer-term target is to meet or exceed both
local Qwen references on a fresh, diverse, paired panel with matching inputs
and scoring. A development score, a narrow slice or a confidence interval
including zero cannot establish parity. For that claim require at least as
many hits as each reference and a nonnegative lower paired confidence bound
against each on a locked broad panel. Neither Qwen nor confirmation runs here.

## Controls and learning

Use the repository at 58f6043 and the committed implementation pinned in the
plan. Control for each track is its own initial state. The existing joint 98M
checkpoint (97,539,072 parameters) includes the four upper bidirectional blocks
for ranking and a causal language path. Start a 350,806,016-parameter model
with entirely random weights, 26 layers, width 1024, 16 heads, hidden width
2816, same four-block ranking path and tied embedding. The unused span head
in the new model is untrained. No imported weights or teacher responses.
Both use context 1024, FP32 and the existing train-only BPE. Use seed 27010301
for both input streams and initialization, and 27010302 for choice order.
Fresh AdamW per track, betas 0.9 and 0.95, bias correction, weight decay
0.1, norm clip one. Warm up 100 updates to 0.00001 on 98M and 0.00025 on
351M, then decay by cosine toward a tenth on a 200M input-token schedule.

Interleave language and multiple-choice updates. The smaller model alternates
them. The larger model uses three language updates per choice update to
build a foundation. Each language batch contains two packed sequences,
uniform family and then source weighting. All real shifted tokens contribute,
answer tokens have double weight. For choices, train on shuffled options and
their reversed order. Average the two cross-entropies and add 0.25 times the
symmetric Jensen-Shannon divergence in restored option coordinates. This
tests a training package, not the isolated effect of one change. Draw a source
uniformly and bucket by encoded width with up to 2,048 padded positions per
paired batch. No answer position or source identifier goes to the head.

Use Fresh47 original train only. Protect all internal, practice, external,
pilot and confirmation groups or overlaps, including the two January
inventories. Scan siblings before selection. Check train/dev group, prompt
and known body separation. Exclude spent two- and three-option questions
from independent tests. Use only 4–8 displayed choices from aqua_rat,
commonsenseqa, cosmos_qa, logiqa, medqa, openbookqa, qasc and race.
Block conflicting labels, position-dependent choices and repeated stems
across splits. Keep up to 6,000 clean choice rows per training source by
bounded reservoir. Draw up to 48 unused development groups per source,
at least 160 total across at least six sources. Seed 27010300. No choice
development outputs inspected before all chronological endpoints are sealed.
Retire those groups after the study. Development answer loss uses fixed
diagnostic batches (seed 991, two batches of two sequences per retained
source). They are for repeated monitoring only.

## Equal compute and safety

One supervised worker with exclusive GPU lease, light monitoring, two models
and separate optimizer and sampler states. Target 1,800 seconds of synchronized
training per track, within a single two-hour hard wall and monotonic cap.
Choose the track with less cumulative training time in short alternating slices.
Measure dispatch through synchronization, including compiled steps. Exclude
pacing, data preparation, shared supervision, evaluation and checkpoint I/O.
Report actual split. This is a time allocation, not measured per-model joules.
Checkpoint each track early, periodically and at its chronological endpoint.
Save optimizer, both sampling streams and exposure. Retain two rolling
checkpoints per track. Stop on user STOP, AC loss, unsafe telemetry or
temperature, low resources, failed integrity or numerical error. Pace on
drain and rest per PowerWatch. No automatic retry, extension or promotion.
Partial stages have no decision. Break off training with a shutdown reserve
if clocks expire. Further stages need separately frozen plans.

## Decision

Primary for 98M is final minus starting dual-order accuracy on the locked
choice panel. Report per-source counts and a paired 95% percentile bootstrap
(10,000 within-source draws, seed 30122033). Advance the update to a fresh
comparison only if the lower bound is positive and macro development answer
loss rises by at most 2%. For 351M require improved macro answer loss and
a complete recoverable checkpoint to justify further training. Report its
choice change as descriptive. One seed per track, different initializations,
learning rates and training objectives prevent a size-effect claim.
