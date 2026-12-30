# Longer 197M campaign, 30 December 2026

One new supervised run capped at 5,400 seconds including endpoint inference.
Prepare and audit separately without model inference. Require AC power,
PowerWatch, a free GPU lease, memory checks, STOP handling, light monitoring
and the exact frozen plan. No retry, extension, promotion or selection
among checkpoints. Keep inputs, scores by item and weights private.

## Training

Initialize from the single audited shared FP32 backbone and its two heads.
For 197M insert fourteen residual identity blocks below the four
bidirectional blocks. Keep the 98M control unchanged at initialization.
Use seeds 30124001 and 30124002, matched batches within seed, new
AdamW optimizers, and opposite size orders between seeds. Each fit takes
1,800 updates. This matches training examples and updates. Compare actual
time and memory separately. No Qwen data, adapters or previous screen
checkpoints. The two sizes receive different compute budgets per update.

In each shuffled block of 20 updates use 14 choice, three reading and
three language updates. For choices, shuffle option positions and train
all layers with cross-entropy plus 0.25 times a hinge loss for the
highest-scoring incorrect alternative (margin 0.5). Balance by family
and source before sampling length buckets. Use passage-span likelihood
for reading. Rehearse short math, factual and other language targets.
Use Fresh47 original training records only. Exclude all held groups,
normalized prompts and recognized passage bodies, including all three
retired panels. Save rolling recovery snapshots and evaluate fixed
development probes at 600 and 1,200. Use the final weights at 1,800
for the 1,021 nonpilot questions. Do not select by the intermediate scores.

## External choice test

Use the test split of [cais/mmlu](https://huggingface.co/datasets/cais/mmlu)
at revision c30699e8356da336a370243923dbaf21066bb9fe, MIT per its dataset
card. This is a private zero-shot transfer sample, not the official MMLU
metric. Use 64 questions per subject from 12 preselected subjects (see
the sampler). Require four distinct, parseable alternatives. Exclude
overlapping normalized 12-word runs from question stems against all
Fresh47 prompts, and repeated stems or such runs within the draw.
This cannot rule out semantic overlap. Sample without conditioning on
answer position, store only original question strings and displayed
options for inference, and keep the labels sealed. Retire this sample
after one comparison. No external records enter training.

Freeze all policies and the draw before training. Freeze the four final
weight hashes before any external pass. Compare the original shared
model and both seeds of both sizes with the same two-order mean scorer.
Require complete journals and an audited draw before grading any arm.
Primary contrast is 197M vs matched 98M on external choices, reported for
both seeds. Also report differences vs shared start, development changes
by route and family, empty and length-limited outputs, and within-subject
paired 95% bootstrap intervals. The seeds share test questions. Require
positive gains with lower bounds above zero on both seeds and no losses
in development choices or passage reading vs the start before calling
this evidence of a size advantage. This study cannot establish Qwen parity.

### Feasibility amendment before inference

A label-free preparation check could retain only 53 nonoverlapping
formal logic stems, below quota. US history and world history also had
many shared passages. Replace these three sources with college mathematics,
US government and politics, and prehistory. Keep the 12-word exclusion
and equal quotas. No labels or predictions were inspected, and the first
preparation produced no panel or training run.
