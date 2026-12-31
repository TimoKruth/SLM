# Binding questions to competing factual answers

This is a development study on **spent training facts**. The previous
[acquisition experiment](../acquisition-2026-12-30/REPORT.md) found many
wrong outputs equal to another trained target. Can the model learn to
discriminate among alternatives as it generates the answer?

## Comparisons

Start from the same shared 97,539,072-parameter FP32 model as acquisition.
Reuse its 192 original training records and complementary halves,
immutable prefix, four training headers, unmodified training questions,
four test forms and 30 separate factual development items. No fresh
sample or external run. Source, selection and prior overlaps are given in
the [earlier protocol](../acquisition-2026-12-30/PROTOCOL.md). Recheck the
cohort digest and token masks. Only the 96 taught examples may contribute
labels or alternatives. Earlier code is at d162d4c, the battery policy at
a9cb270. Pin this protocol, code, inputs and model in the new plan.

Cross two factors within each half and seed (30127001 and 30127002).

1. Uniform shuffled batches or same-type batches. Each round visits
   every fact once in twelve batches of eight. Each type divides into full
   batches. Randomize type-batch order each round. Each item sees the
   same header at the same round, repeated eight times per header.
   Composition and order both change. Keep the exact example multiset,
   including IDs, headers, token IDs and label masks, per round.
2. Ordinary mean per-example token loss or that loss plus 0.5 times
   an extra discrimination loss. For each type, build a tree of token
   prefixes from the taught answers including EOS. At each prefix with
   multiple distinct possible next tokens, compute cross-entropy over
   only those tokens. Average over branching positions per example,
   then across examples. Never present alternatives at inference. The
   training inputs, batches and optimizer settings must match exactly
   between the two loss conditions at fixed grouping, half and seed.

For each of 16 fresh rank-16 adapters update only the same 712,704
parameters in the last six blocks as before. Use the same frozen-prefix
cache for every arm. Run 384 updates per fit at batch eight, 32
presentations per fact, fresh AdamW (0.9, 0.95), bias correction, weight
decay 0.01, gradient clipping at one, 24-step warmup to 0.0003 and cosine
decay to 10%. Reverse fit order on seed two. Evaluate only the final
reloaded weights and an unmodified parent. Use greedy generation,
16 tokens on probes and 256 on development. No candidate lists, retrieval
or answer constraints during evaluation.

## Decision and scope

Primary contrast is extra loss versus ordinary loss under mixed batches.
Primary measure is normalized exact accuracy with both instruction and
question wording changed, among 192 taught questions per seed. Report
wins, losses, descriptive paired 95% intervals from 10,000 resamples
within type, and wrong responses equal to another taught target.
Report the other three matched contrasts separately. Analyze the same
items when omitted by the opposite adapter and report all four prompt
forms, all-form success, length stops and each adapter's development
result. Pair halves by item, never combine development hits across
adapters. The two seeds share questions. Length stops count as misses.

Call the primary intervention promising for a fresh cohort only if both
seeds gain at least five of 192 and reduce wrong taught-target matches,
without losing original-form hits or omitted joint hits on either seed.
No adoption, no generalization claim and no effect on a future independent
test. A negative result remains in the log.

## Power and deadline

One supervised attempt, 3,600 seconds total including all rest, completed
by 05:30 CET on 31 December 2026. Start only with at least one full
budget left, on mains with a quiet GPU, stable charge at or above 60%
and fresh PowerWatch telemetry. Check again in the worker. Use
`fastcycle.power_budget` to pace and rest at synchronized boundaries,
with a 45% floor, in addition to the stock supervisor, light monitor,
memory checks, STOP and exclusive lease. No retries, no extension,
no Qwen and no system power-setting changes. If admission never becomes
possible, close as unstarted. Finish all overnight work by 06:00 CET.

### Cache implementation before launch, 31 December 2026

The acquisition packer emits eight frames even when wording augmentation
is off. For this study, verify that the final four match the first four
in every int32 token and target mask. Abort if they differ. Cache only the
four frames used by the registered schedule. The FP32 activation tensor
then contains 4 × 96 × 63 × 768 elements (70.875 MiB per fit), halving
its storage and reducing prefix calls from 96 to 48 per fit. These
are layout calculations. End-to-end speed and peak memory are unmeasured.
This leaves the acquisition study and its original files unchanged.
