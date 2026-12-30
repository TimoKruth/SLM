# Adapter check on new internal groups

The six extra math answers and the short outputs were observed on reused
development questions. Check the two adapters on additional groups. No
further optimization or checkpoint choice on these groups. Freeze the
sampler, worker, analysis, policies and endpoint hashes before drawing.
Keep the seed, key and all per-item outputs private.

## Sampling and scope

Use the original Fresh47 development pool with one observation per group.
Exclude the training and confirmation groups, the full standard development
suite including the retired pilot, the paired passage diagnostic and the
previous 464-group panel. Use that panel's **request strings only** to
exclude matching prompts and their groups. Also exclude normalized prompt
and known passage-body duplicates. Use the same context and eligibility
checks as the earlier internal replication. Draw with system entropy once.

Focus on two affected routes. Draw up to 96 ordinary generation items per
source for the six short-answer training sources and up to 16 option
items per eligible source. Skip passage extraction, which has no changed
parameters. Mix the selected items into one common order. The worker gets
only the questions. This is deliberately stratified and cannot estimate
accuracy on the full development suite or independent domains. Some facts,
formats or historical exposures may recur. No new Qwen comparison.

## Systems and outcomes

Run the following policies once in the specified order. Use the same
batches of eight, maximum 256 generated tokens, two-order option scoring,
and no external assistance. Keep one GPU lease, light monitoring and a
600-second total cap. Record incomplete attempts without retry.

1. Shared FP32, unchanged.
2. Shared FP32 with the short-answer adapter.
3. Shared FP32 with both route-specific adapters.
4. Shared 8-bit with the short-answer adapter.
5. Shared 8-bit with both route-specific adapters.

Reconstruct the secret draw and grade only after all five journals have
passed completeness, routing and unchanged-path checks. Use the common
original scorer with length stops counted as misses. The **primary** outcome
is paired correct-count change on the generation items from 1 to 2. Report
length stops and token counts on that same set. Secondary comparisons
are option accuracy from 2 to 3, 8-bit versus FP32 for the same policies,
and accuracy across the three math sources on the generation route.
Give descriptive 95% paired bootstrap intervals from 10,000 resamples
within source and method. Report all results, including regressions. Use
no result on this sample to select a configuration. Retire the sample
after the first complete analysis.
