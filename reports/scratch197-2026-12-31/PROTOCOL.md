# A 26-layer decoder from scratch, round one

Registered 31 December 2026. The user set an absolute end at **07:00 CET on 1 January 2027**.
Preparation, waiting for safe admission and all rests consume the window.
The latest admission check is before 06:56. End updates by 06:58 and reserve
the last two minutes for checkpoint publication, monitoring and verification.
Respect the earlier of the wall and monotonic deadlines.

## Question and interpretation

Can a randomly initialized 26-layer decoder learn the mixed task distribution
within this first window? The earlier [depth experiment](../long197-2026-12-30/REPORT.md)
started from trained weights and identity blocks. Here the control is the same
random network at step zero. The primary diagnostic is the change in mean
per-source teacher-forced answer cross-entropy from initialization to the
last complete scheduled development measurement after at least one update.
Report all complete measurements and actual token exposure. A decrease and
a valid chronological checkpoint justify considering further training.
If a measurement is missing, leave the change unresolved. No selection by
loss. One seed, one time window and repeated batches give no independent
estimate of uncertainty or size effect. A future comparison needs a matched
smaller control and a fresh evaluation. No adoption, Qwen or confirmation pass.

## Training

Use the causal decoder and compiled update from revision 4a1a59f7 with the
accompanying frozen worker. All 196,648,704 parameters use the standard
fresh initialization. There are no auxiliary heads, inherited weights,
identity blocks or restored optimizer or sampler states. Use FP32, 26 layers,
width 768, 12 heads, hidden width 2,048, tied embeddings and 1,024 context.
Use seed 20260916 and the September train-only 16,384-token BPE to keep
tokenization fixed. Fresh AdamW uses betas 0.9 and 0.95, bias correction,
weight decay 0.1 and norm clipping at 1. Warm up over 100 updates to 0.0003,
with cosine decay on a 200M-token clock and a 0.00003 floor. Train on all
nonpadding next tokens in two packed sequences per update, sampling uniformly
by family and then source. Exposure depends on actual charge and throughput.

Use verified Fresh47 original-training records. Filter the complete train and
development frame by group before sampling. Block the historical internal
panels and pilot, confirmation groups, normalized prompts and known passage
bodies, both external inventories by 12-word overlap, and the three practiced
fact cohorts and their question variants. Use private Boolean masks on the
original indices. The September tokenizer predates these extra exclusions.
No claim of semantic independence. The filtered pool contains 2,342,984 train
rows from all 47 sources and 69,721 development rows from 31 sources.
Development repeats two batches of two packed sequences per retained source
with seed 991 at initialization and roughly every 30 minutes. Sampling is
with replacement, including for very small sources. This measures learning
on a fixed diagnostic, without generation or independent testing.

## Control and recovery

The queue is single use. Sample PowerWatch every ten seconds during waiting.
Require stable mains, continuous telemetry, normal temperature, at least 60%
charge, a nonnegative charge trend, flow of at least −2 W and at most 25%
GPU use before admission. Revalidate inputs, idle Ollama, resources and
exclusive GPU lease. Use the project launcher with light monitoring.
Pace on drain, rest at 55% or fair thermal pressure, then require the full
admission reserve to resume work within the same process. Stop for mains
loss, bad telemetry, serious thermal pressure, 45% charge, STOP, process
failure or memory pressure. The supervisor independently checks safety
during training. Save model, AdamW and sampler state at update ten, roughly
every five minutes, before development, on rest and on normal cutoff.
Retain two complete checkpoints. On a safety stop retain the last complete
save and report any unsaved progress. No restart or budget extension.
