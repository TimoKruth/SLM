# Can an explicit answer memory recognize when to stay silent?

31 December 2026. A development experiment on the same spent, original
training records as [acquisition](../acquisition-2026-12-30/PROTOCOL.md).
No new draw. A memory is allowed to store answers. Every result must be
described as assisted recall. A lookup can score well because much of
the question wording is preserved.

## Design

Fit on each of the two existing halves of 96 facts independently. Use
the original question with each of four acquisition headers, one
presentation per header. Each class represents one unique taught answer.
Fit a ridge classifier to the four one-hot copies of each label, no
intercept. Center raw features at their training mean then normalize each
row to unit length (leave zero vectors zero). Solve in float64 using
the sample Gram matrix plus 0.1 times the identity. Save and reload
each fit. No examples, labels or statistics from the opposite half
or development questions enter a fit.

Use all prompt text including instructions. Compare

* **Words** — counts of casefolded Unicode word tokens restricted to the
  fit vocabulary. No learned neural features.
* **Shared** — mean of the final normalized contextual features of
  nonpadding tokens from the shared 97,539,072-parameter model, using
  its choice and span encoder with the last four blocks bidirectional.
  Use the plain tokenizer output without adding markers.
* **Combined** — concatenate each arm's separately centered, normalized
  vector with equal weight (scale both by 1/√2, no second centering).

Choose the maximum output, breaking ties in training record order.
Accept it only if the score is at least 0.50 and the lead at least
0.25. These thresholds apply to all three heads. Scores are not
probabilities. No fallback model and no tuning. Also report forced
choice on taught records. All policies are fit before scoring.

## Evaluation and negative controls

Pair the two halves in source order. Report accepted, correct and
forced-correct totals on each of four forms, separately when taught
and omitted. The primary metric is correct accepted answers under both
wording changes, out of 192 taught questions. Count abstentions as
misses. Compare combined versus words with paired wins, losses and a
descriptive 95% interval from 10,000 resamples within question type.
Report contextual alone versus words as a secondary comparison.
Use normalized exact match. Report accepted counts separately on the
30 factual development prompts for each half. These check coverage only.

As a rejection stress test, keep the full subject body of each taught
question but change what is requested. Swap author and director, map
composer to director, swap country and year. Use the original training
header. Count accepted answers and reuse of the original target.
These edits can yield awkward or ambiguous questions. They have no
gold answers. They test sensitivity to the relation, not correctness.
Report these results even if they invalidate an apparent recall gain.

Consider the combined head worth studying further only with at least
five extra primary hits over words, a paired lower bound above zero,
no more than 5% acceptance on omitted joint questions and no more than
10% acceptance on relation edits. No promotion or generalization claim.

## Resources

One supervised CPU attempt, 900 seconds including all rests, ending by
19:25 CET. Apply the [CPU reserve and admission rules](../binding-cpu-2026-12-31/PROTOCOL.md).
Run separately from adapter training. Preserve pinned inputs, private
features, fits, decisions and power journal. No retries, extensions,
GPU, Qwen or default changes. Publish only aggregate evidence.
