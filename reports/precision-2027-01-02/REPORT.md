# BF16 saved some training time but missed the 10% target

Keep FP32 on both tracks. On this Mac the BF16 backbone improved
synchronized throughput by 7.30% on 98M and 4.56% on 351M. Neither met
the [registered](PROTOCOL.md) 10% minimum for a longer precision trial.
No replica was saved for reuse. The original joint parent and the verified
[351M passage checkpoint](../passage-2027-01-02/REPORT.md) remain available.

## Same training inputs

| Size | Matched steps | Counted tokens per arm | FP32 tokens/s | BF16 tokens/s | Relative gain | Paired 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 98M | 244 | 375,431 | 6,510 | 6,985 | 7.30% | 6.65% to 7.96% |
| 351M | 64 | 105,635 | 1,988 | 2,078 | 4.56% | 3.83% to 5.36% |

For each size both arms consumed the same batch bytes and learning rates
through the shorter prefix. Exclude the first eight updates and retain
only complete blocks of four. Time includes casts, the forward and backward
passes, clipping, AdamW and synchronization. Each interval uses 10,000
paired resamples of blocks. This measures timing variation within a single
interleaved session. Other task mixes, battery conditions and longer runs
could differ. The measurements do not separate the wall cost of each arm.

## Quality after 32 new updates

| Size | FP32 | BF16 | BF16 gained / lost | Same choice | Change in percentage points | Paired 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 98M | 23/96 | 23/96 | 0 / 0 | 96/96 | 0.00 | 0.00 to 0.00 |
| 351M | 20/96 | 18/96 | 4 / 6 | 76/96 | −2.08 | −8.33 to +4.17 |

Both sizes used matching initial weights, optimizer and sampling states
within size. Only BF16 replicas cast the backbone inside differentiation.
Both retained FP32 master parameters and optimizer state. FP32 evaluation
averaged aligned original and reversed logits. The new panel contained
48 AQuA-RAT and 48 RACE groups. All four prediction files were sealed
before grading. The 98M interval collapses because the two choices always
agreed on this small draw. For 351M the 20 disagreements included ten where
both were wrong. Neither result establishes equivalence over longer training.
No Qwen or confirmation testing occurred. Retire the 96 groups.

## Full allocation and replay

| Arm | Active seconds | All updates | All counted tokens |
| --- | ---: | ---: | ---: |
| 98M FP32 | 60.069 | 254 | 392,094 |
| 98M BF16 | 60.139 | 268 | 413,477 |
| 351M FP32 | 60.846 | 73 | 120,564 |
| 351M BF16 | 60.624 | 76 | 125,211 |

The run lasted 358.702 seconds from 09:54:37 to 10:00:36 CET on 2 January
2027 within a 900-second limit. The less-used size and then precision
received each new update through a final whole step. Total throughput was
2,931 counted tokens per wall second including startup, evaluation,
pacing and verification. All 23 PowerWatch samples showed mains and normal
thermals. The battery read 86% at start and finish. The guard paced 11 of
31 checks. System GPU use averaged 83.61%. There was no retry or extension.

The [receipt](preparation.json) freezes 290 inputs. The [aggregate](aggregate.json)
records timings and hashes. The local CPU audit reconstructed all 671 batch
hashes, timing allocation, RNG endpoints and sealed scores. Run
`.venv/bin/python -m tools.train_precision_report` locally and
`python3 -S -m tools.train_precision_evidence` to verify public totals.
