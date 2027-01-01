# Continue the 26-layer decoder to 100 million tokens

1 January 2027. Continue the [first round](../scratch197-2026-12-31/REPORT.md)
from its verified step 28,834 at 52,716,294 tokens. The user authorized
training to 100 million and then benchmarking both sizes. This registration
covers training. The subsequent paired benchmark has a separate registration,
one-hour cap and start after successful training.

Use the same 196,648,704 FP32 parameters, tokenizer, filtered indices, seed
20260916, AdamW moments, sampler RNG, step count and 200M-token learning
rate clock. No fresh warmup. Code base 1a73ffb plus the registered modules.
Do not modify the parent. Sample two complete packed sequences per update.
The endpoint is the first whole update reaching at least 100,000,000
nonpadding targets, following the September 98M snapshot convention.
Freeze predicted step, tokens, RNG state and source totals via CPU replay
before training. Require agreement and a recoverable checkpoint.

The hypothesis is that further exposure will reduce mean per-source
answer loss on the same 31 development sources. Repeat the round-one
diagnostic every 30 minutes. Use the subsequent endpoint benchmark's
identical diagnostic against the last complete first-round reading.
Descriptive only, one seed and repeated small samples. No confidence
interval or model selection from these readings.

Use one supervised start with 57,600 seconds total, both clocks and
120 seconds reserved for the last save. Stop early at the token target.
Check AC, available memory, idle GPU, charge and PowerWatch before launch.
Use the shared lease, light monitoring and the previous battery policy.
Pace on drain, rest at 55%, require the full 60% admission reserve to
resume. Stop on lost mains, serious thermals, invalid telemetry, 45%,
STOP, nonfinite updates or failure. Save at ten added updates, then every
five minutes, before development, on rest and on reaching the target.
No retries, extension, adoption or grading of partial comparisons.
