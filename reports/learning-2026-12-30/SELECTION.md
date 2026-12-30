# Testing a single merged model and order sensitivity

This development follow-up was designed after observing the first Raw
score and both Ordered and Repeat scores. Raw seed two is still in
progress. Keep both Raw seeds regardless of their individual scores.

Use three networks. The shared start is the control. Average the two Raw
endpoints with equal weight to reduce seed variation. As a second merge,
average all eight final fits equally to measure how much the data mix
matters. Average FP32 tensors in fixed order. Copy the common, frozen
prefix without arithmetic. Preserve a single 97,539,072-parameter model
per merge. No generation adapters, retrieval or benchmark LLMs.

Compare three policies on the same 723 development choices. In all cases
map option ends back into the original coordinates before averaging.

1. Dual uses the ordinary forward and reverse order.
2. Balanced averages all cyclic shifts and their reversals, removing
   duplicate permutations. Every option occupies each position equally.
3. Calibrated uses Balanced minus half the mean forward and reverse score
   without question context. Apply this correction only to explicit
   options, blank completion and inline choices. Leave boolean and
   entailment labels at their ordinary two-order scores in both new
   policies. These labels carry an informative prior.

Use unchanged greedy generation and span extraction per network on the
other 298 questions. Keep the 256-token limit. Verify the shared network
reproduces the saved control choices. Measure paired changes by source
and family, uncertainty and extra forward passes. Performance numbers
for development describe the whole diagnostic, with common work reused.

Lock a single candidate for the new internal panel. Among non-control
policies with at least 363 choice and 50 passage hits and at most 33
generation cutoffs, take the highest total correct. Break ties by fewer
option evaluations and then fixed order (shared, Raw mean, all mean).
If none qualify, use the Raw mean with Dual and record the failure.
The fresh comparison is a diagnostic even if the development gate fails.
Never replace the default. One supervised development pass, capped at
900 seconds ending by 21:00 CET, no retry or extension.
