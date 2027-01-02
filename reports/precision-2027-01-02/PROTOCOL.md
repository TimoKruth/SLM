# Does a BF16 backbone accelerate both training tracks on this Mac?

2 January 2027, base 5b21f13. This is a disposable throughput experiment.
No trial state can become a parent or replace a research checkpoint.

## Matched inputs

Compare FP32 with the optional BF16 backbone on 98M and 351M. Keep FP32
master parameters, heads, losses, gradient clipping, AdamW and evaluation.
Both 98M replicas start at the original joint parent with fresh AdamW.
Both 351M replicas restore the verified passage endpoint, step 6,778
at 11,284,788 tokens, including AdamW, both RNGs and cumulative learning
rate. Preserve the [passage](../passage-2027-01-02/PROTOCOL.md) language
and natural choice streams and training settings. Omit passage matching.
Use only natural two-order consistency on every second small and every
fourth large update. Each replica gets an independent copy of the same
size-specific stream. Check batch bytes and schedule on CPU.

## Timing

One supervised light-monitored lease, 900 seconds hard wall and monotonic
cap with 90 seconds shutdown reserve. Allocate 60 synchronized training
seconds to each of four replicas, allowing a last whole step. Always pick
the less-used model size with remaining work, then its less-used unfinished
precision. Break ties in favor of 98M, FP32. Count dispatch through MLX
synchronization including casts, optimizer and compilation. Exclude CPU
batch preparation, evaluation and power delays. Keep the existing pacer,
rest and STOP rules, mains, fresh telemetry, memory and thermal guards.
No retry, partial decision, extension, promotion or saved model. Require
at least 32 updates per replica. Keep the full timings and exposure.

Within each size compare synchronized tokens per second on the common
prefix of steps after eight warmup updates. Report the ratio of BF16 to
FP32 speed, with a paired percentile interval from 10,000 resamples of
complete four-update blocks (seed 27010292, excluding a trailing partial
block from both the point and interval). Report total wall throughput for
the interleaved trial. One session cannot separate device drift or assign
wall delays and electrical energy to individual arms.

## Quality guard

Lock dual-order FP32 scores after exactly 32 new updates per replica.
Use 48 fresh AQuA-RAT and 48 fresh RACE groups, original distractors,
the passage draw rules with retired_passage and retired_matched and
seed 27010291. Keep all inherited sibling, practice, external, specialist,
diagnostic and holdout exclusions. Retire all 96 groups. Seal all four
journals and the training ledger before grading. Report matched accuracy,
paired changes with the standard within-source bootstrap and agreement.
No selection on confirmation or Qwen. Recommend a longer BF16 trial only
if each size gains at least 10% matched speed, loses at most two net hits
and all gradients, losses and state checks pass. This small, short
comparison cannot establish quality equivalence or Qwen parity.
