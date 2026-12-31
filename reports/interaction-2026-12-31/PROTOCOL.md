# Do token alignments help a frozen choice model?

31 December 2026. Development screen. In the [previous screen](../context-choice-2026-12-31/REPORT.md)
a correction trained on pooled option states lost six answers. That
study averaged away the location of individual question terms. Here
the extra head reads the original token embeddings. Test whether letting
each option token attend to individual stem tokens helps beyond a
uniform stem average. The shared choice prediction is always available.

## Data and method

Reuse the pinned 23,943 original training examples from 27 sources and
their two-order shared logits. Recheck all training records against the
four retired internal panels and both sets of external requests before
any fit. Fail if any match. Reuse the same 723 nonpilot development
choices, with the same frozen shared logits, original display order and
scoring. Check the hashes of both cached logit files against the prior
private result and the hashes in this study. Keep the 298 other routes
out of this comparison. No new sample. Save all decisions before grading.

Tokenize the visible stem and each option separately. Keep up to 96
stem and 24 option tokens, retaining both ends in equal parts on
overflow. Record clipping counts. Compare these four matched fits.

- Two seeds, 311241 and 311242. Train uniform then attention for
  seed one, reverse this order for seed two. Fix identical initialization
  and example order within seed. No source, correct position, option
  index or task type as input to the extra head.
- Freeze the shared SLM's 768-wide embedding. Apply the same seeded
  Gaussian projection (311240) to 64 coordinates with row RMS
  normalization. Map these vectors through a learned shared 32-wide
  tanh layer. For each option token compare with the masked mean of
  mapped stem vectors in the control. In the treatment use their
  weighted mean, with softmax weights from the token's dot products
  against mapped stem words scaled by the square root of the width
  (divide by √32). Apply masks before normalization.
- Feed the token, context, product and absolute difference into a
  64-wide tanh projection. Combine masked mean and maximum across
  option tokens, then a 32-wide tanh layer and a scalar tanh correction
  per option. Use zero-initialized final weights. Add the correction
  to the stored dual-order logit, without a trainable scaling factor.
- Minimize multiclass cross entropy over valid choices. Three passes,
  shuffled batches of 64, last batch retained. AdamW with bias
  correction, betas 0.9 and 0.95, learning rate 0.001, weight decay
  0.01 and gradient norm clipping at one. Use the final reloaded
  weights after 1,125 steps per fit. No early stopping or selection.
  Score each fit and the two within-method mean corrections. Verify
  permutation equivariance of every new head by reversing option order
  at evaluation and requiring agreement within 0.00001 on valid logits.
  This check cannot replace an answer.

## Analysis and decision

Primary comparison is the attention mean versus the unmodified shared
model on all 723. Compare it also with the uniform mean to isolate
alignment. Report per-source and overall accuracy counts, changes,
wins, losses, and 95% paired intervals (10,000 resamples within
source). Separate 446 small and 277 larger choice sets as in the
previous protocol. Advance for a future independent study only if
the attention mean gains at least eight hits overall, exceeds the
uniform mean, both attention seeds beat shared, and neither answer-set
size loses hits to shared. This is a heavily reused screen. Source and
choice count remain confounded. No default change or Qwen claim.

One CPU campaign under the [reserve rules](../binding-cpu-2026-12-31/PROTOCOL.md)
and existing clocks, STOP, exclusive lease, mains, PowerWatch and light
monitor. Require 5,400 seconds available before 19:25 CET. Include
all four fits, feature setup, rests and decisions in this cap. Keep
the trained weights, batches, logits and raw results private. No
overlap with another campaign, retry or extension.
