# Data quality, curriculum and factual recall

**The original data policy gave the highest development score on both
seeds.** With the new training mix it reached 441 and 437 of 1,021,
compared with 434 for the shared start. These gains are small relative
to the uncertainty in paired differences. Filtering reduced accuracy,
ordering partly recovered it, and repetition increased verbatim recall.

## What changed

Each fit started from the same shared FP32 network with 28,320,768
trainable parameters. The embedding and first eight blocks stayed fixed.
Each seed had 1,600 choice updates, 640 reading updates, 480 short language
updates and 480 factual updates. The [protocol](PROTOCOL.md) specifies
the controls, budgets and criteria. The factual mix and 3,200-step length
both changed relative to the preceding study. These data cannot isolate
the effect of extending training alone.

| Data policy | Seed | Total / 1,021 | Choice / 723 | Span / 141 | Generation / 157 | Length stops |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Shared start | — | 434 | 363 | 50 | 21 | 33 |
| Raw | 1 | 441 | 368 | 50 | 23 | 1 |
| Raw | 2 | 437 | 368 | 48 | 21 | 1 |
| Clean | 1 | 426 | 357 | 48 | 21 | 1 |
| Clean | 2 | 428 | 357 | 49 | 22 | 0 |
| Ordered | 1 | 429 | 360 | 48 | 21 | 1 |
| Ordered | 2 | 432 | 360 | 50 | 22 | 0 |
| Repeat | 1 | 431 | 360 | 49 | 22 | 1 |
| Repeat | 2 | 427 | 356 | 49 | 22 | 1 |

**Data quality.** The original-training reservoir supplied 114,834
eligible non-factual route records before additional filters. Of those,
7,780 were removed, leaving 107,054. The reasons comprised 4,744 multiple
span matches, 2,730 position-related wordings, 281 options colliding after
stripping punctuation, 20 duplicates and five options without word
characters. A further 151 unusable choice records were excluded from
both policies before this count. Multiple answer locations can be valid.

Clean also interleaved groups and target indices. The training scripts
matched source and padded width for every slot. On seed one, Clean
increased choice group coverage from 6,883 to 7,173. It lost 11 correct
choices on each seed. This comparison tests a combined data policy, so
the results do not identify which filter or sampling change caused losses.

**Curriculum.** Ordered reused the identical Clean batches, including
permutations, and reordered 1,591 and 1,595 of 1,600 choice batches by
the starting model's training loss. Mean loss in successive quarters of
the 400-update windows rose from 0.45 to 1.42 and from 0.43 to 1.45.
It gained three and four correct answers over Clean and met the
development screening rule on both seeds. It remained below Raw and
the shared start.

**Knowledge acquisition.** The single-pass policies showed the model
1,920 distinct original training facts once each. Repeat used the same
number of presentations for 240 facts shown eight times each. Seed one
gained five correct development answers over Clean. Seed two lost one.

| Recall diagnostic | Shared start | Raw, Clean and Ordered, each seed | Repeat, each seed |
| --- | ---: | ---: | ---: |
| 96 exposed facts, original instruction | 3 | 3 | 28 |
| Same 96 questions, changed instruction | 0 | 0 | 0 |
| 96 facts omitted from these continuations | 2 | 2 | 1 |

The two Repeat models answered the same 28 original questions correctly,
including the three the parent already knew. A change to the instruction
alone removed all 28 successes. This is prompt-dependent memorization.
The omitted facts also came from the original training partition and may
have been seen before these continuations. No exposure diagnostic is a
held-out generalization score.

## Paired development differences

Wins and losses count questions only the candidate or only the control
answered correctly. The last column gives the change in percentage points
and a 95% paired bootstrap interval from 10,000 resamples within source.

| Comparison | Seed | Wins / losses | Difference [95% interval] |
| --- | --- | ---: | ---: |
| Raw vs start | 1 | 34 / 27 | +0.69 [−0.78, +2.16] |
| Raw vs start | 2 | 33 / 30 | +0.29 [−1.18, +1.76] |
| Clean vs Raw | 1 | 38 / 53 | −1.47 [−3.23, +0.39] |
| Clean vs Raw | 2 | 34 / 43 | −0.88 [−2.55, +0.78] |
| Ordered vs Clean | 1 | 7 / 4 | +0.29 [−0.29, +0.98] |
| Ordered vs Clean | 2 | 10 / 6 | +0.39 [−0.39, +1.18] |
| Repeat vs Clean | 1 | 5 / 0 | +0.49 [+0.10, +0.98] |
| Repeat vs Clean | 2 | 1 / 2 | −0.10 [−0.39, +0.20] |

The seeds share questions. The intervals omit uncertainty from training
randomness, multiple comparisons and repeated development inspection.
The apparent effect of repetition on seed one did not replicate.

## Cost

| Fit | Training positions | Update time (s) | Development inference (s) | Peak MLX during fit (MiB) |
| --- | ---: | ---: | ---: | ---: |
| Raw 1 | 1,314,433 | 304.4 | 26.3 | 2,203 |
| Raw 2 | 1,324,549 | 277.5 | 21.5 | 2,253 |
| Clean 1 | 1,309,128 | 309.1 | 25.1 | 2,222 |
| Clean 2 | 1,315,031 | 293.4 | 17.5 | 2,259 |
| Ordered 1 | 1,309,128 | 309.2 | 26.2 | 2,245 |
| Ordered 2 | 1,315,031 | 265.5 | 18.9 | 2,277 |
| Repeat 1 | 1,307,799 | 303.7 | 25.6 | 2,173 |
| Repeat 2 | 1,313,702 | 256.4 | 21.1 | 2,275 |

The campaign ran 19:11:21–19:57:22 CET on 30 December 2026. All 25,600
updates and endpoint evaluations finished in 2,761.273 seconds of the
3,000-second cap. PowerWatch logged 184 samples on mains with normal
thermals, mean system CPU 84.62% and GPU 98.29%, maximum gap 19.197
seconds. System load varied. The supervisor recovered from transient
process-list errors during admission checks. No fit was restarted.

[Detailed aggregate](aggregate.json) ·
[Verification](../../OPERATIONS.md#diagnose-training-data-order-and-recall)
