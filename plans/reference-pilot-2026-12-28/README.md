# Matched reference pilot preparation

The [completed pilot report](../../reports/reference-pilot-2026-12-28/REPORT.md)
records the results and audit for these plans.

[Plan digests and settings](preparation.json) identify the local plans under
`runs/dev-pilot-2026-12-28/ready/`. They use the final chronological SLM
checkpoint, `qwen3.8:27b` and `qwen4:35b-a3b-q4_K_M`. Qwen 3.6 is excluded
from this pilot. The historical comparison and original profiles are preserved.

The deterministic development sample covers 46 sources across all 13 families.
HotpotQA has no direct holdout. Each source contributes one item, with a second
item from each of the six single-source families. Each model sees the same
52 tasks in the same order. Only 43 tasks have internal correctness proxies.
The nine tasks requiring external grading remain unscored. No confirmation
items or previously generated answers were used to select the sample.

Ollama 0.40.21 reported matching tags, metadata and content digests for both
local references in separate metadata-only server sessions. Both servers
exited with no resident models. All three plans passed read-only inspection,
including five Qwen 3.8 blob entries, six Qwen 4 entries and the SLM weights.
The 52 prompts fit every profile. SLM output space ranges from 420 to 998
tokens. Qwen has a 1,024-token generation allowance with thinking disabled.

These are preparation checks. They do not measure model performance. Each
launch requires fresh admission and an explicit budget. Do not retry partial
runs or treat this sample as a full evaluation. See the [pilot procedure](../../BENCHMARK_SETTINGS.md)
and [audit instructions](../../OPERATIONS.md).
