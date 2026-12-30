# A small accuracy difference and a large change in answer length

On 997 additional internal questions the [selected model](SELECTION_RESULTS.md)
scored **399 (40.02%)** and the shared control scored **396 (39.72%)**.
The candidate gained 21 answers and lost 18. Both were correct on 378
and missed 580. The net change of +0.30 percentage points has a 95%
paired interval of −0.90 to +1.51 points. **This comparison does not
establish an accuracy improvement.** The default stays unchanged.

| Route | Questions | Shared | Raw mean | Wins / losses | Difference in points [95% interval] |
| --- | ---: | ---: | ---: | ---: | ---: |
| Choose an option | 735 | 338 | 341 | 18 / 15 | +0.41 [−1.09, +1.91] |
| Copy a passage span | 80 | 33 | 32 | 1 / 2 | −1.25 [−6.25, +2.50] |
| Generate an answer | 182 | 25 | 26 | 2 / 1 | +0.55 [−1.10, +2.75] |
| Overall | 997 | 396 | 399 | 21 / 18 | +0.30 [−0.90, +1.51] |

The intervals use 10,000 paired resamples within source. They describe
question variation on this mix of sources. They omit uncertainty from
training seeds, model selection and broader distribution changes. All
route intervals include zero. Net gains were concentrated in reading
and extraction (+3) and medical knowledge (+1), with a loss in language
meaning (−1). Family and source totals are in the [aggregate](evening.json).
Routes describe how an answer was produced. A reading task can be a
multiple-choice question.

## What changed in generation

Length stops fell from 23 to zero with the same 256-token limit.
A separate count of the saved causal responses shows a pronounced shift
toward very short answers. The parent generated 9,329 tokens on the 182
questions, median four, with 69 answers at most two tokens long. The
candidate generated 386 tokens, median one, with 132 answers at most two
tokens long. Its longest answer was 11 tokens. One extra correct answer
is little evidence that the shorter responses contain more knowledge.

Both models ran 1,470 option-order evaluations. In the single measured
order, shared then candidate, the two full inference passes took 161.79
and 16.43 seconds, including 148.84 and 5.93 seconds for non-choice
batches. Peak MLX memory was 2,391 and 2,424 MiB. Short generations avoid
holding batches open for long sequences. Fixed run order, cache warmth
and variable machine load limit timing comparisons. These measurements
cannot establish faster decoding per token or predict other workloads.
Preparation and the independent CPU replay are outside the 226.857-second
supervised window. All 16 PowerWatch samples showed mains and normal thermals.

## Coverage and retirement

The [policy](PANEL_PROTOCOL.md) and model selection were fixed before
sampling. Both answer journals were completed and checked before grading.
The audit recreated the draw from the original split and exclusion files.
No new training decisions used these outcomes. The sample covers 27 of
38 eligible sources across 11 families. ARC supplied 16 items, DREAM 15,
GSM8K 37, MATH 25 and WiC 24. The remaining represented sources supplied
40 each. No eligible groups remained for CB, COPA, DROP, MultiRC, QuaRel,
Quartz, Quoref, ROPES, SQuAD, WIQA or WSC.

These groups come from familiar benchmark sources. They are distinct
under the documented overlap checks, with no semantic independence
guarantee. Different coverage rules prevent direct comparisons with
earlier development or Qwen scores. No Qwen model ran on these questions.
This draw is retired permanently. Only private request text may be used
to reconstruct exclusions. Keep answers, references, weights and the
sampling key private.
