# One comparison on additional internal groups

Lock the [development selection](SELECTION.md), both weight hashes, the
inference and grading code, and this policy before sampling. Run the
shared start with its ordinary dual-order scoring and exactly one
candidate. The candidate must match the development rule even if it did
not qualify. No new training decisions can use the panel. Keep all examples,
selection randomness, item keys, predictions and weights private.

Take up to 40 distinct groups per scorable source from original train
records reserved in the Fresh47 development pool. Exclude the ordinary
development suite (including the pilot), earlier diagnostic prompts,
the three retired internal panels and recognized passage bodies. Filter
the retired external stems by 12-word runs. Screen all candidates against
the complete training and confirmation partitions for matching groups,
normalized prompts and recognized passage bodies. Use the existing
reference-layout, original split and length checks. Randomize candidates
without conditioning on answer position, score or model confidence.
Require at least 300 questions across 15 sources. Report missing sources
and quota deficits. This is a new sample within existing benchmark
sources. Semantic independence and cross-domain transfer remain unproven.

Use only the original questions for inference. Both models receive the
same requests. No source names, gold labels or keys are given to the
models. Use identical prompt-only routing, span extraction and greedy
generation with 256-token limit. Freeze both complete journals before
opening the private scoring key. Recreate the draw and check hashes
and ordering. Score with the same development grader. Retire the entire
draw after this comparison, including if interrupted.

The primary measure is the paired change in overall correct answers with
10,000 bootstrap resamples within source. Report wins, losses, performance
by source, family and route, output limitations and actual cost. No
promotion or claim of progress against Qwen. One supervised pass capped
at 600 seconds with the same resource guards, ending by 21:00 CET.
