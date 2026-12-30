# Storage and inference cost

On the frozen joint endpoint only, compare FP32, FP16 transformer matrices
with FP32 embeddings and norms, and MLX affine 8-bit and 4-bit quantization
of all backbone linear layers and the tied embedding, using groups of 64.
Keep both task projections in FP32. Convert without calibration, save and
reload each representation before measurement. No changes to training,
decoding, prompts, grouping or output limits. One pass in this order on
the 1,021 and 448 development items in batches up to eight, with an overall
900-second cap. Fully audit every pass before scoring. Report measured
file sizes, agreement, correct counts, paired gains and losses and summed
inference time. Exclude loading and file writing from inference time.
Device conditions and order can affect timings. Never use these results
to replace a locked replication arm.
