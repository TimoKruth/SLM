# Filtering and interleaving have different effects

**The original comparison bundled two changes.** Applying the record
filters to ordinary shuffled queues scored 442 and 443 of 1,021.
Interleaving groups and answer indices on the same eligible pool lowered
those totals to 426 and 428. The sampling change warrants investigation.
These exploratory results cannot establish that the filters alone improve
accuracy. The overall intervals include zero on both seeds.

| Policy | Total /1,021 | Choice /723 | Passage /141 | Generation /157 | Length stops |
| --- | ---: | ---: | ---: | ---: | ---: |
| Shared start | 434 | 363 | 50 | 21 | 33 |
| Raw | 441, 437 | 368, 368 | 50, 48 | 23, 21 | 1, 1 |
| Filter only | 442, 443 | 370, 372 | 49, 50 | 23, 21 | 1, 2 |
| Filter and interleave (Clean) | 426, 428 | 357, 357 | 48, 49 | 21, 22 | 1, 0 |

Each pair shows the original two seeds in order. With only filtering,
one seed lost a passage hit compared with Raw. Both fits scored 3/96
on exposed facts, 0/96 with a changed instruction and 2/96 on omitted
facts. No improvement in memorization appeared with one presentation.

## Matched contrasts

The [follow-up protocol](FILTER_PROTOCOL.md) was fixed after observing
Raw and Clean, before opening the separate internal comparison. It
preserved the weights at initialization, optimizer, 3,200 updates, task
order, source and width per slot, permutation seeds and all factual
batches. The builder reconstructed the Raw and Clean inputs exactly
while creating the two Filter inputs. Reference scores were recomputed
from their original development journals. All contrasts reuse development
questions. Each interval uses 10,000 paired resamples within source.

| Change | Seed | Overall wins / losses | Overall difference in points [95% interval] | Choice wins / losses | Choice difference in points [95% interval] |
| --- | ---: | ---: | ---: | ---: | ---: |
| Filter − Raw | 1 | 19 / 18 | +0.10 [−0.98, +1.27] | 16 / 14 | +0.28 [−1.25, +1.80] |
| Filter − Raw | 2 | 23 / 17 | +0.59 [−0.59, +1.76] | 20 / 16 | +0.55 [−0.97, +2.21] |
| Clean − Filter | 1 | 33 / 49 | −1.57 [−3.33, +0.20] | 27 / 40 | −1.80 [−3.87, +0.42] |
| Clean − Filter | 2 | 28 / 43 | −1.47 [−3.04, +0.10] | 23 / 38 | −2.07 [−4.15, 0.00] |

Interleaving increased coverage of distinct choice groups from 6,881
to 7,173 and from 6,555 to 6,779. More groups did not produce higher
accuracy here. The intervention changes which items appear before
a queue is exhausted. It cannot isolate a pure ordering effect or identify
the effect of any single filter.

## Timing and limits

The two Filter fits took 345.26 and 397.12 seconds of measured update
time. Development inference took 26.26 and 41.90 seconds. Peak MLX memory
during training was 2,271 and 2,269 MiB. The supervised window used
887.937 of 1,000 seconds, with all 56 PowerWatch samples on mains and
normal thermals. System load varied. [Public aggregate](filter.json).

This was a development diagnostic only. It did not influence the locked
panel. The additional [Raw curriculum plan](CURRICULUM_PROTOCOL.md)
was prepared and its synthetic permutation test passed. Filter finished
at 20:45:41 CET. The 900-second budget could no longer fit by 21:00.
That optional plan was never started and has no model result. The
original [curriculum experiment](TRAINING.md) completed on both seeds.

## Why the sampling contrast cannot establish an ordering effect

A [post hoc reconstruction](queues.json) matched each choice row to the
source queue that produced it. It regenerated the full encoded record,
option order, positions and target and checked those against both saved
training tables. For each source, intersecting the two multisets of
normalized prompts counts the examples present in both, ignoring order
and respecting multiplicity.

| Seed | Choice examples per fit | Common prompts | Replacements | Changes in target counts | Changes in displayed position counts |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 7,196 | 203 (2.8%) | 6,993 | 449 | 327 |
| 2 | 6,802 | 140 (2.1%) | 6,662 | 400 | 277 |

The final two columns give the minimum number of replacements needed to
match marginal histograms within source, summed across sources. The
first uses the original option index, the second its shuffled position.
Both comparisons had identical source totals and a common eligible pool.
Interleaving ran **before** the finite draw stopped. The two policies
used almost entirely different subsets. This can happen even when they
start from the same shuffle, because the interleaver can consume the
other end of a queue first.

MRPC lost five and two development hits on 31 questions, while its target
histograms differed by 75 of 388 and 57 of 342 training examples.
QQP also showed sizable histogram shifts but gained zero and two hits.
These descriptive comparisons cannot assign causality to label balance.
Future order-only experiments should select a finite stream once, retain
all permutations and targets, and verify exact multiset equality before
training. The completed Ordered versus Clean experiment used identical
batches and changed only their order.
