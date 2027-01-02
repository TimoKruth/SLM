# Does training against an answer-only baseline improve math ranking?

2 January 2027, base 19736b7. The [paired gap](../gap-2026-12-30/REPORT.md)
included poor math accuracy. The [empty-stem trial](../blank-2027-01-02/REPORT.md)
did not qualify its 98M update. Rather than forcing answer-only scores to
be uniform, test whether the question raises the correct option above
its answer-only baseline. Concentrate the small model's choice updates
on the existing 6,000 AQuA-RAT training records. Preserve the scarce
remaining nonmath groups. This single-seed study cannot separate the
effects of changing the objective and changing the training mix.

## Two time-matched tracks

Use the original 98M joint parent and fresh AdamW. Alternate general
language and math choice batches. For each training question, encode a
random permutation of the options twice, once with the question and once
without it, retaining the original label coordinates. With full logits
F and answer-only logits B, train equally on cross entropy of F and of
F minus stop_gradient(B) against the true label. Mask invalid options
after subtraction. No gradients through the answer-only view. Inference
uses the unchanged dual-order ranker with full input.

Continue the verified [passage](../passage-2027-01-02/REPORT.md) 351M
endpoint at cumulative step 6,778 and 11,284,788 tokens with AdamW, both
random streams and all counters. Use the existing three language updates
per paired consistency update, all eight training choice sources. Both
tracks retain the 47-source language pool and tandem FP32 settings,
1,024 context, double answer weight, seeds 27010301/27010302, peak
rates 0.00001/0.00025, 100-step warmup and unit clipping. Use no partial
weights, confirmation selection or Qwen supervision.

## Panel and decision

Apply the frozen Fresh47 masks and quota selection to AQuA-RAT only.
Block siblings using retired_retention (including tandem, practice and
all three diagnostic cohorts) and retired_matched. Preserve the split,
pilot, specialist and external exclusions. Require 320 independent
supported display questions after capacity checks and deduplication
by group, normalized prompt, stem and recognized passage. Shuffle once
with seed 27010331. Retire all selected groups regardless of outcome.

Seal initial and chronological final full and empty journals, fixed
diagnostics, ledger and checkpoint hashes before scoring. Average aligned
original and reversed logits. The 98M primary endpoint is final minus
initial full accuracy with a paired percentile 95% interval from 10,000
within-source bootstrap draws, seed 30122033. For further research require
a lower bound above zero, increased full minus empty hit count and at most
a 2% relative increase in fixed macro diagnostic answer loss. For 351M
require verified state restoration, initial loss within 0.00001 of its
parent and at least 2% relative loss reduction. Report both full and
empty results and time shares. No automatic adoption, broad capability,
model-size or Qwen parity claim.

## Limits

One exclusive light-monitored campaign. Give each track 600 seconds
of synchronized training, dispatching the next whole update to the
less-used track. Exclude evaluation, saves and pacing from the split.
Hard cap 2,700 seconds by wall and monotonic clocks, including all pauses
and a 180-second shutdown reserve. Save after ten updates, every 300
active seconds and at the endpoint. Require mains, fresh PowerWatch,
battery and thermal admission, memory and disk headroom, verified inputs
and no competing jobs or STOP. Retain pacing and rest. Close on unsafe
conditions, integrity or numerical failure. No retry, extension or partial
decision. Reconstruct the panel, batches, states and scoring on CPU.
