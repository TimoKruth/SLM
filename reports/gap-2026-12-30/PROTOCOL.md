# Six-phase development campaign, 30 December 2026

One fixed 12:45–15:45 CET window including preparation and audits. The
individual caps are 2,400 seconds for the choice study, 3,600 for the
depth study, 900 for final SLM inference, 1,800 for Qwen 3.8 and 1,200
for Qwen 4. Require the full cap to fit before each launch. Use only
training-split Fresh47 examples, no teacher data or pretrained weights.
Light monitoring, STOP, mains, PowerWatch and exclusive GPU controls apply.
No automatic retries, extensions, default changes or checkpoint selection.

## Phases 1, 2 and 5 — selecting and checking answers

Cache frozen FP32 shared-model features once for up to 512 distinct groups
per eligible option source. Draw from a bounded training reservoir, retaining
one example per group and rejecting prompt duplicates. Use the same records
for all heads and both seeds. Track unique exposure, repeated draws, source
counts, hard examples and comparisons against the frozen model's predictions.
Every choice is encoded separately with its question and without distractors.
Store the final option state and, separately, original two-order logits.

Compare three new 128-hidden-unit models. The independent model scores
each state. The comparator adds a difference from the candidate centroid
and a margin against the strongest wrong choice. The residual verifier
uses centered states, both order scores and their disagreement to refine
the original logits. Fit all three on four shuffled passes. For a fourth
control fit the same verifier with an easy-to-hard first pass, two shuffled
passes and an equal-size last pass split between uniform draws and replay
of mistakes or small-margin rows from the frozen model. Use two seeds.
Measure every policy on all 723 supported development items and retain
the same other 298 outputs for the 1,021-item comparison.

For both verifiers also test a fixed confidence gate. Keep the original
answer when the mean-logit lead is at least 0.8, otherwise choose between
the two strongest candidates with the verifier. On development, qualify
a policy only if it adds at least five correct answers over the frozen
choice baseline on each seed. Rank by the lower of the two gains, then
the mean and then fixed declaration order. Use the mean logits of both
seeds for that policy. If none qualifies, keep the original scorer as
primary and still test the fixed curriculum gate separately as exploratory.
The CPU and GPU speed of feature reuse is a development convenience.
Count the extra encoder work required by the verifier at inference.

## Phases 3 and 4 — math, factual answers and capacity

Start from the same shared FP32 model. Compare 12, 26 and 48 layers.
Insert identity-initialized residual blocks below the four bidirectional
layers. Use identical batches within seed across sizes. Fit on short
answers, explicit worked calculations from training solutions and factual
questions. Record training exposure, memory, throughput, endpoint scores
and changes to the other routes. Use two seeds per depth, 300 updates
each. This is a fixed-update continuation screen, not converged pretraining.
Do not promote larger weights from this screen. Keep a separate assisted
result for verified calculations and training-only factual retrieval.

## Phase 6 — fresh comparison

Freeze all participating models and inference policies before generating
any answers. Draw up to eight additional groups per scorable source. Exclude
training, confirmation, ordinary development suites, pilot, paired passages
and both previous replication panels by group, normalized prompt and known
passage body. Use only old question strings for exclusions. No new synthetic
templates or Qwen-produced training examples. The draw tests new groups
from familiar sources and cannot establish external generalization.

One common final-answer request per item, native wrappers, greedy SLM,
non-thinking Qwen 3.8 and Qwen 4, 256 tokens each. Compare the frozen
routed FP32 shared model, the selected option rule with short-answer
generation, the fixed curriculum gate with short answers, and a separate
assisted system. Keep reference scores hidden until all passes are complete.
The primary outcome is selected neural system versus frozen shared model.
Report paired wins, losses, denominators, descriptive 95% within-source
bootstrap intervals, family coverage, failures and the Qwen gaps. Retire
the panel immediately. No promotion or tuning on this panel.
