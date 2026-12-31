# Separating question identity from distracting words

31 December 2026. Scaling the marker projection helped [choose the
right field](../scale-2026-12-31/REPORT.md), yet even stable routing
left most answers wrong. The next development question is whether
the side path mixes too much generic wording and causal history
into the signal identifying a practiced question.

## Four matched conditions

Use the [paired author design](../author-pairs-2026-12-31/PROTOCOL.md)
and [scaled gate](../scale-2026-12-31/PROTOCOL.md) throughout. Reuse
the same spent 192 training questions, recheck both external exclusion
lists and the retired internal panels, and leave the underlying model
frozen. No additional question draw or template selection.

Use six new seeds 311251–311256. For each half and seed fit all four
of the following conditions, with identical initial trainable values,
optimizer state, mixed batches, teacher forcing and schedule. On odd
seeds use halves A then B and the listed order. On even seeds reverse
both. Use 384 updates per fit, 48 fits overall.

1. **Base** uses uniform averaging within each question field and
   the scaled gate. Keep the existing equal weight of the causal
   and question components.
2. **Rare** changes only the question pooling. Count distinct questions
   in that fit's 96 original training questions containing each token.
   Give a token with document count d > 0 weight log(97 / (1 + d)).
   Assign zero to unseen and ubiquitous tokens. Divide the weighted
   sum by the total mass. Fall back to the unweighted average for
   zero total mass. Keep marker embeddings unchanged. Neither the
   answers, the alternative wordings nor omitted questions contribute
   counts. Store the frequency vector for each half.
3. **Double** uses the original pooling. In the readout only, replace
   R(R(z) + R(q)) with R(R(z) + 2 R(q)), where z is the causal state
   and q the gate-weighted combination of normalized question vectors.
4. **Both** combines the two changes. This is the primary treatment.

Use the same full-vocabulary greedy limit, balanced swaps, original,
new-partner and new-partner-with-changed-wording conditions. Evaluate
all final reloaded adapters on all 1,152 requests, including omitted
questions. Share frozen prompt state within a batch and compare every
twelfth batch (starting at zero) to direct decoding on every fit.
Require exact token and stop-length agreement. Alternate execution
order as before. No alternative answer selection.

## Decision and limits

Primary contrast is **both versus base** on fully solved taught pairs
with changed wording and a new partner. Compare rare and double
separately with base as secondary ablations. Show responses, other
author substitutions, cutoffs, gate weights and fully solved pairs.
Use 10,000 paired resamples of pairs within half per seed, plus the
exact two-sided sign probability across nontied seeds for the primary
contrast. Never pool repeated questions as independent evidence.
Require gains in fully solved pairs on all six seeds, median gain
at least five of 96 pairs, fewer substitutions summed across seeds
and stable routing by the previous criterion on at least five seeds
for the combined treatment to merit replication. Secondary contrasts
cannot substitute for the primary. A positive result could reflect
the repeated question bodies or training vocabulary. It would not
establish general factual recall, relation awareness, new question
transfer or independent benchmark improvement.

One supervised CPU attempt, light monitoring and the
[reserve policy](../binding-cpu-2026-12-31/PROTOCOL.md). Require the
entire 7,200-second budget before 19:25 CET. This includes setup,
all fits, evaluations, rests and integrity checks. No overlapping
campaign, retry, extension, Qwen call, GPU switch or adoption. Keep
the training records, answers and weights private.
