# Fixing truncated answers alone cannot recover practiced accuracy

31 December 2026 · Post-hoc analysis · [Per-seed bounds](bounds.json)

The [author](../weighting-2026-12-31/REPORT.md) and
[similar-distractor](../neighbors-2026-12-31/REPORT.md) comparisons
both used a scaled base and a combined method that gave more weight to
the question and its distinctive tokens. **Every seed lost correct
answers on the original practice pairings, even after granting the
combined method credit for every one of its length stops.** On the
changed prompts, the gain in fully solved pairs survives the opposite
assumption, giving the base credit for its length stops instead.

## How large could the effect be?

Each range spans six seeds within one cohort. A negative difference
favors the base. The last column gives the endpoint of the bound that
most challenges the observed direction.

| Practice material | Outcome on taught questions | Observed combined minus base | After favoring the losing method |
|---|---|---:|---:|
| Authors | Original pair, correct / 384 | −17 to −2 | −16 to −2 |
| Similar distractors | Original pair, correct / 384 | −68 to −39 | −58 to −26 |
| Authors | New partner and wording, fully solved / 96 | +13 to +16 | +11 to +16 |
| Similar distractors | Similar partner and wrapper, fully solved / 96 | +4 to +15 | +2 to +12 |

For instance, on seed 311261 the combined method got 249 practiced
responses right against 309. Even crediting four cutoffs would give
it 253, still 56 short. This calculation applies to individual answers.
A fully solved pair requires four answers across the two display orders
and both requested questions. For the wrapped condition one seed's
lower bound on the individual-answer gain is zero. Its fully solved
pair gain still has a positive lower bound.

## Calculation and limits

Keep every response that ended normally fixed. Allow any subset of
responses stopped at 16 tokens to become correct. In each half with
C correct answers, T cutoffs and P solved pairs, at most C + T answers
can be correct. Each new pair needs at least one repair and four total
hits, so at most min(P + T, floor((C + T) / 4)) pairs can be solved.
Add the halves per method. Subtract the base upper bound from the
observed combined result for the lower difference. For the upper
difference, subtract the observed base from the combined upper bound.
These conservative limits may include outcomes that cannot be attained
on the actual prompts.

The bounds describe a change confined to truncated outputs. Changing
training, the readout or the stopping model could also change normally
terminated answers. The bounds cannot predict those effects. They are
not confidence intervals. Seeds used the same practiced questions.
There was no new training, grading or access to private responses.
No results from the [interrupted study](../position-2026-12-31/REPORT.md)
enter this analysis.

**Decision.** Treat accuracy on original pairings as a separate
requirement in the next study. A change to stopping behavior alone
cannot address the whole deficit. Retain the current default.

Run `python3 -S -m tools.cutoff_bounds` to validate both source
aggregates and reproduce the bounds. Use `--print` to see all seeds,
including the new-partner condition without the wording change.
