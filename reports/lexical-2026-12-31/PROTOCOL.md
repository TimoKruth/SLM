# Can inexpensive text features complement the shared choice head?

Registered on 31 December 2026. **Development only.** Option selection
accounted for most of the gap on the [retired comparison](../gap-2026-12-30/REPORT.md).
The [margin study](../choice-audit-2026-12-30/PAIRS.md) left little basis
for switching to the runner-up. Here a separate, supervised scorer can
disagree with the original model using additional information.

## Design

Use the verified Fresh47 original training split. Reproduce the December
reservoir of up to 3,500 examples per source (seed 30124000). Keep
parseable option tasks with one matching rendered target. Exclude all
held-out groups, normalized prompts and recognized passage bodies,
the four retired internal panels and recognized 12-word overlaps with
the retired 768-question external sample. Exclude ambiguous canonical
answer sets, duplicates and relative references to option positions.
Never train on development, pilot, confirmation or evaluation answers.

Fit one CPU linear conditional softmax model with an independent logit
per candidate, using a single shared weight vector. It can observe
the visible question, the option texts and parsed task format. Source
names, option positions, SLM scores and reference answers are unavailable
to the feature function. Hash text features into 2^20 slots. Use overlap,
length and negation patterns, words and word pairs in candidates,
and associations between question and answer terms. All examples
receive equal mass. Initialize to zero and train four passes with
shuffled batches of 64 questions, seed 311201, sparse AdaGrad with
step size 0.12 and initial accumulator 0.1. Use the final reloaded
weights. No selection on the training loss.

Use the saved FP32 forward and reverse scores of the shared network
in the [merge study](../learning-2026-12-30/SELECTION_RESULTS.md).
Use only its 723 nonpilot development choices. Produce all scores before
grading. Keep ties in displayed order. Compare these fixed policies.

- Control uses the mean of the two orderings in display coordinates.
- Lexical uses the CPU scorer alone.
- **Primary** adds half the lexical logit to the control logit.
- Secondary adds the full lexical logit.

Report total correct, coverage, per-source counts, changed predictions,
gains and regressions, and paired descriptive 95% intervals from 10,000
within-source resamples. Also give results on the 277 questions with
four or more options. The 298 other routes are outside the comparison.
Advance the primary mix to an independent group check only if it gains
at least eight of 723 without losing hits on the four-or-more subset.
A reused development gain does not establish transfer. A separate
classifier would be a system improvement, never a gain in the unaided
SLM. No default change.

## Budget and evidence

Run once in a new private directory with the stock supervisor and light
monitor. Limit to 1,200 seconds and finish by 18:30 CET on 31 December.
Use one CPU process at reduced priority and single-thread math. No model
loads on the GPU. Require AC, fresh continuous PowerWatch samples, normal
thermals, charge at least 25% with nonnegative five-minute change and
90-second net flow at least −2 W to start. Stop at 20%, on power loss,
abnormal thermals, missing telemetry or net discharge over 5 W.
Honor the original clocks, STOP, memory admission and exclusive lease.
No automatic retry. Preparation, validation and reporting are separate
CPU work within today's 20:00 end. Retain all local records privately.
