# Which training change preserved accuracy? · 30 December 2026

**Freezing the lower layers preserved the most accuracy at the lowest cost.**
It scored 429 and 434 out of 1,021, compared with 416 and 419 for plain
cross-entropy training of all layers. The shared starting model scored 434.
Keep the September default and the original shared experimental model.
None of the new fits beat the shared start.

## Three matched comparisons

Each entry gives correct answers on the same development set. The shared
start is the 98M multitask model. Margin is the saved 98M control from the
[previous campaign](../long197-2026-12-30/REPORT.md). The six new fits
began independently from the shared start and used the same training
batches as Margin within seed.

| Training | Seed | Total / 1,021 | Choices / 723 | Spans / 141 | Generation / 157 | Length stops |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Shared start | — | 434 | 363 | 50 | 21 | 33 |
| Margin | 1 | 417 | 344 | 51 | 22 | 1 |
| Margin | 2 | 424 | 354 | 48 | 22 | 0 |
| Plain cross-entropy (CE) | 1 | 416 | 345 | 49 | 22 | 1 |
| Plain cross-entropy (CE) | 2 | 419 | 348 | 49 | 22 | 0 |
| CE at quarter rate | 1 | 425 | 355 | 49 | 21 | 9 |
| CE at quarter rate | 2 | 431 | 362 | 48 | 21 | 12 |
| CE with lower layers frozen | 1 | 429 | 357 | 50 | 22 | 1 |
| CE with lower layers frozen | 2 | 434 | 363 | 50 | 21 | 3 |

1. **Objective.** Removing the choice margin penalty lowered the total by
   one and five. There is little evidence that the penalty alone explains
   the losses in the previous campaign.
2. **Learning rate.** Lowering the peak from 8e-6 to 2e-6 improved CE by
   nine and twelve, mostly through choice accuracy. The second seed lost
   one span compared with CE. Both seeds generated fewer correct answers
   and hit the output limit more often than CE.
3. **Freezing.** Keeping the tied embedding and the first eight blocks
   fixed improved CE by 13 and 15. This was the only change to meet the
   [screening rule](PROTOCOL.md) on both seeds. It retained choice and
   span accuracy relative to CE. Relative to the shared start it fixed
   21 and lost 26 answers on seed one, then fixed 25 and lost 25 on seed
   two. Length stops dropped sharply, yet generation gained at most one
   correct answer. No model returned an empty answer.

## How uncertain are the differences?

Wins and losses count questions only the candidate or only the control
got right. Differences and 95% intervals are in percentage points.

| Candidate vs control | Seed | Wins / losses | Overall difference | Choice difference |
| --- | --- | ---: | ---: | ---: |
| CE vs Margin | 1 | 12 / 13 | −0.10 [−1.08, +0.88] | +0.14 [−1.11, +1.38] |
| CE vs Margin | 2 | 7 / 12 | −0.49 [−1.27, +0.29] | −0.83 [−1.94, +0.28] |
| Quarter rate vs CE | 1 | 28 / 19 | +0.88 [−0.39, +2.25] | +1.38 [−0.28, +3.18] |
| Quarter rate vs CE | 2 | 40 / 28 | +1.18 [−0.39, +2.74] | +1.94 [−0.14, +4.01] |
| Frozen vs CE | 1 | 35 / 22 | +1.27 [−0.20, +2.74] | +1.66 [−0.28, +3.60] |
| Frozen vs CE | 2 | 39 / 24 | +1.47 [0.00, +2.94] | +2.08 [+0.14, +4.01] |

Every overall interval includes zero. Against the shared start, the frozen
fits changed accuracy by −0.49 [−1.76, +0.78] and 0.00 [−1.27, +1.27].
Intervals use 10,000 paired bootstrap resamples within source. Both seeds
share the same questions. The intervals cover question sampling for
these fits and omit seed uncertainty, multiple testing and repeated
development use. This screen cannot establish generalization or a smaller
gap to Qwen. No external, confirmation or retired pilot items were tested.

## Speed and verification

| Fit | Seed | Update time (s) | Positions/s | Peak MLX (MiB) | Development inference (s) |
| --- | --- | ---: | ---: | ---: | ---: |
| CE | 1 | 250.8 | 3,176 | 3,605 | 12.8 |
| CE | 2 | 196.1 | 4,044 | 3,605 | 10.7 |
| Quarter rate | 1 | 185.3 | 4,298 | 3,656 | 36.8 |
| Quarter rate | 2 | 186.3 | 4,257 | 3,605 | 28.2 |
| Frozen | 1 | 87.9 | 9,058 | 2,553 | 15.3 |
| Frozen | 2 | 86.3 | 9,190 | 2,553 | 18.2 |

Training updated 28,320,768 of 97,539,072 parameters in the frozen fits.
The audit checked every final tensor against the starting weights. Both
frozen prefixes matched byte for byte. Freezing reduced peak MLX memory
by about 29% relative to CE. Training took 2.3–2.9 times as long with
all layers trainable under CE. Timing varies with machine load. The
inference column covers all 1,021 questions, including generation, whose
output lengths differed. Freezing provided no observed inference speedup.

The supervisor ran from 15:06:04 to 15:25:32 CET, using 1,168.215 of the
2,700 seconds allowed. Each fit used 1,800 updates, with 796,546 training
positions per fit on seed one and 793,122 on seed two. Light monitoring
recorded all 10,800 updates. PowerWatch logged 77 samples on mains power
with normal thermals, mean system GPU utilization of 93.42% and mean CPU
utilization of 77.83%. The longest sampling gap was 15.131 seconds.

For a future development experiment, the frozen configuration is a
cost-effective control. The open question is how to gain correct answers
on new tasks while retaining existing skills. This campaign tested each
change separately and gives no evidence about combining them.

[Aggregate metrics, family scores and paired intervals](aggregate.json) ·
[Public checks and private replay](../../OPERATIONS.md#verify-the-three-training-comparisons)
