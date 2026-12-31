# Does a persistent prompt signal help factual generation?

31 December 2026. Registered during the CPU binding study, before
inspecting any of its answers. Assess a separate neural intervention
on the same spent facts. All learned parameters belong to the generator.
There is no retrieval, candidate list or rule for choosing answers.

## Matched intervention

Freeze the shared 12-block FP32 causal backbone with 97,539,072 total
parameters including its two unused task heads. At an answer position let
z be its final normalized hidden vector. Let q be the mean of the input
token embeddings up to and including the entire answer header. Exclude
padding, the answer, and any token subsequently generated. Compute q once
per question. R denotes rescaling to unit root mean square with 1e-6
added to the mean square inside the square root.

- Local control uses x = R(z).
- Persistent prompt uses x = R(R(z) + R(q)).
- Feed z + SiLU(x A) B into the unmodified tied vocabulary projection.
  A and B have shapes 768 × 464 and 464 × 768. Independently initialize
  A from a standard normal divided by √768 and B to zero, identically
  across conditions for a given seed. Exactly 712,704 trainable values,
  matching the count in binding. Use all 16,384 tokens in cross-entropy
  and in greedy generation. No change to the original model files.

Use the [binding study](../binding-2026-12-30/PROTOCOL.md) cohort, both
complementary 96-item halves, its two seeds and its exact shuffled mixed
batches, four headers, target masks and per-example mean token loss.
Apply 384 updates per fit at batch eight with AdamW, clipping and the
same schedule shape as binding, but peak 0.003. Cross both conditions,
both halves and both seeds. Run local then persistent on a then b for
seed one and reverse the full order for seed two. Cache each frozen
final state at supervised positions and each prompt mean once per half.
These caches are private and reusable across fits in this campaign. Check
the prompt boundary against actual tokenizer output on every record.
Keep prompt vectors separate from teacher-forced hidden states.

## Evaluation

Reload every final adapter. Use the same four probe forms as acquisition
and 30 separate factual development items, in batches of at most eight.
Use the frozen greedy decoder with 16 tokens on probes and 256 on
development. No answer lookup or teacher forcing during evaluation.
Report normalized exact matches with length stops counted as misses,
all-form success, by-type joint hits, substitutions of another taught
target, and development counts per adapter. Pair the complementary fits
by fact for taught and omitted results, never by observed success.
Record setup, updates, token counts, evaluation time, peak memory,
adapter and cache sizes and power conditions. Training time excluding
feature preparation is not end-to-end speed.

Primary contrast is persistent minus local on the 192 taught questions
with both wording and header changed, separately for each seed. Use
paired counts and 10,000 within-type resamples as in binding. Call this
promising only if each seed gains at least five primary hits, has fewer
wrong taught-target substitutions and loses no original-form or omitted
joint hits. This tests the contribution of the prompt path under this
specific readout. It cannot isolate the architecture from the learning
rate in comparisons with earlier studies. These are memorization probes.
No claims of transfer, selection by score or default change.

## Limits

One separate supervised MLX CPU attempt under the
[CPU charge rules](../binding-cpu-2026-12-31/PROTOCOL.md), at most 2,400
seconds including setup, rests and evaluation. Finish by 19:25 CET.
Require the whole budget before admission. No overlap with another
campaign, retry, extension, Qwen call or GPU switch. Retain all outcomes
including failures. Only aggregate evidence may be published.
