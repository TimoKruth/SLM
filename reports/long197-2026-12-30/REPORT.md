# Longer 197M training campaign · 30 December 2026

**Keep the September default and the original shared experimental model.**
After 1,800 updates the larger model beat the matched 98M control by one
external question on the first seed and lost by five on the second. Both
differences are uncertain. Development accuracy fell on both seeds and
training took roughly twice as long. Neither seed met the
[predefined requirements](PROTOCOL.md) for a size advantage.

## External transfer

All five models answered the same 768 four-option questions. Each score
uses the mean over two orders of the choices. Wins and losses count
questions where only one model in the pair answered correctly.

| Model | Seed | Correct / 768 | Accuracy | Change vs shared start in percentage points (95% interval) |
| --- | --- | ---: | ---: | ---: |
| Shared start | — | 203 | 26.43% | — |
| 98M | 1 | 205 | 26.69% | +0.26 [−1.95, +2.47] |
| 98M | 2 | 216 | 28.13% | +1.69 [−0.78, +4.30] |
| 197M | 1 | 206 | 26.82% | +0.39 [−2.60, +3.52] |
| 197M | 2 | 211 | 27.47% | +1.04 [−1.95, +4.04] |

| Primary comparison | Wins | Losses | 197M minus 98M in percentage points (95% interval) |
| --- | ---: | ---: | ---: |
| Seed 1 | 56 | 55 | +0.13 [−2.60, +2.87] |
| Seed 2 | 58 | 63 | −0.65 [−3.39, +2.21] |

Intervals use 10,000 paired bootstrap resamples within subject for external
questions and within source for development. They measure question sampling
uncertainty for these specific fits. Both seeds saw the same test questions,
so pooling them as independent observations would overstate precision.

The sample covers 64 questions each from 12 subjects of the pinned
[MMLU test split](https://huggingface.co/datasets/cais/mmlu/tree/c30699e8356da336a370243923dbaf21066bb9fe).
The protocol records three subject substitutions made during label-free
preparation. Screening against every Fresh47 split excluded two candidates
with overlapping 12-word runs. Deduplication within the draw and this
screen cannot exclude semantic overlap. The external data supplied no
training examples. All four final weight hashes were locked before the
external passes. Grading began after all five prediction journals passed
validation. **This sample is permanently retired.**

Uniform random guessing has an expected accuracy of 25%. The narrow
subject mix and question filters limit generalization. This comparison
provides neither an official MMLU score nor evidence of closing the gap
to Qwen, which did not participate.

## Development

| Model | Seed | Total / 1,021 | Choice / 723 | Span / 141 | Generation / 157 | Length stops |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Shared start | — | 434 | 363 | 50 | 21 | 33 |
| 98M | 1 | 417 | 344 | 51 | 22 | 1 |
| 98M | 2 | 424 | 354 | 48 | 22 | 0 |
| 197M | 1 | 407 | 335 | 50 | 22 | 0 |
| 197M | 2 | 402 | 336 | 43 | 23 | 0 |

No answers were empty. The two 197M runs eliminated all length stops
but gained only one and two correct generated answers. Relative to the
shared start they lost 28 and 27 correct choices. Overall differences
were −2.64 percentage points [−4.90, −0.39] and −3.13 [−5.29, −1.08].
The second seed also lost seven passage spans. These are familiar
development questions used repeatedly in research.

| Family | Questions | Start | 98M seed 1 | 98M seed 2 | 197M seed 1 | 197M seed 2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Commonsense and social | 167 | 70 | 65 | 68 | 64 | 65 |
| Dialogue | 30 | 15 | 14 | 16 | 14 | 14 |
| Entailment | 133 | 78 | 79 | 81 | 72 | 72 |
| Factual knowledge | 30 | 0 | 0 | 0 | 0 | 0 |
| Language meaning | 93 | 62 | 57 | 59 | 57 | 58 |
| Logical reasoning | 30 | 19 | 19 | 17 | 15 | 17 |
| Mathematics | 124 | 15 | 14 | 15 | 15 | 16 |
| Medical knowledge | 30 | 11 | 10 | 8 | 8 | 7 |
| Multilingual reading | 30 | 13 | 12 | 11 | 12 | 10 |
| Reading and extraction | 161 | 66 | 65 | 68 | 67 | 61 |
| Science and causality | 193 | 85 | 82 | 81 | 83 | 82 |

## Training and cost

Each run began with the same 97,539,072-parameter shared model. Inserting
14 identity blocks produced the 196,651,008-parameter variant. Within each
seed the models received identical batches. The larger model ran first on
seed 30124001 and second on 30124002. Each fit used fresh AdamW state,
a peak learning rate of 0.000008, 1,260 option updates with a margin
penalty, 270 span updates and 270 language updates. All layers trained.
Probes at 600 and 1,200 updates had no role in selecting endpoints.

| Model | Seed | Training positions | Update time (s) | Peak MLX (MiB) | Development inference (s) |
| --- | --- | ---: | ---: | ---: | ---: |
| 98M | 1 | 796,546 | 170.5 | 3,605 | 12.7 |
| 98M | 2 | 793,122 | 166.0 | 3,605 | 10.9 |
| 197M | 1 | 796,546 | 336.4 | 6,405 | 20.3 |
| 197M | 2 | 793,122 | 379.7 | 6,405 | 20.4 |

The campaign ran from 13:56:14 to 14:16:11 CET, using 1,196.865 seconds
of the 5,400-second cap. Update time sums training steps only. PowerWatch
recorded AC power and normal thermal state on all 80 samples, mean GPU
utilization of 95.16% and a maximum sampling gap of 15.068 seconds.
Light monitoring captured all 7,200 updates. No retries or extensions ran.

## What to isolate next

The [earlier 300-update screen](../gap-2026-12-30/DEPTH.md) used a different
training mix and objective. Its 443/1,021 result cannot isolate the effect
of training longer. In this experiment the largest choice losses came on
questions with displayed options, down 24 and 17 correct. All four fits
shared only five choice losses and six gains relative to the start.
Pre-clipping gradient norms exceeded one on over 99% of steps in every
fit. This observation alone cannot establish why accuracy fell.

A follow-up should first compare the margin penalty with cross-entropy
alone on identical batches at 98M. Then test a lower learning rate or
freeze the lower layers, changing one factor at a time. Use development
for those decisions and reserve a fresh external sample for confirmation.

[Aggregate results by subject and family](aggregate.json) ·
[Development choices by source and gradient diagnostics](choices.json) ·
[Public checks and private replay](../../OPERATIONS.md#verify-the-longer-197m-campaign)
