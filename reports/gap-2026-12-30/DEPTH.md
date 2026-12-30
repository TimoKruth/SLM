# Does adding layers help?

**The 197M model is worth testing again.** It answered nine more development
questions correctly than the starting model on each seed. Its advantage
over continuing at 98M was seven and six questions. Both differences are
small relative to the number of predictions that changed. The 352M model
lost ground in passage reading and answer selection on both seeds.

## What was measured

Every run started from the same shared 97,539,072-parameter FP32 model.
New blocks went immediately below its four bidirectional layers. Zero
attention-output and feed-forward down projections preserved the initial
function. Training updated the decoder with AdamW and a peak learning rate
of 0.000008. The two task heads received no new classification supervision.

Each size took 300 updates of four examples per seed. The two schedules
ran in opposite size order. Within a seed, all sizes used identical saved
batches with 1,200 distinct questions. Each contained 300 GSM8K examples
with explicit calculations, 150 short MATH and 150 TabMWP answers, 150
each from SciQ and TriviaQA, and 100 each from SNLI, SQuAD and GoEmotions.
The two schedules processed 107,934 and 109,415 nonpadding positions per
size, with 10,563 and 10,633 answer targets. These are incremental counts.

| Layers | Seed | Correct / 1,021 | Choices / 723 | Spans / 141 | Generation / 157 | Generation limits | Wins / losses vs start |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 12, start | — | 434 | 363 | 50 | 21 | 33 | — |
| 12 | 1 | 436 | 363 | 51 | 22 | 29 | 28 / 26 |
| 12 | 2 | 437 | 366 | 47 | 24 | 30 | 23 / 20 |
| 26 | 1 | 443 | 365 | 52 | 26 | 24 | 45 / 36 |
| 26 | 2 | 443 | 370 | 49 | 24 | 25 | 46 / 37 |
| 48 | 1 | 423 | 357 | 40 | 26 | 12 | 46 / 57 |
| 48 | 2 | 409 | 347 | 40 | 22 | 23 | 44 / 69 |

The first 32 option questions and 32 passage questions served as a
forgetting check every 100 updates. The starting score was 20/64. At
26 layers the scores were 24, 20, 23 and 23, 22, 22. These small probes
missed some losses visible in the full 48-layer evaluation. No early
checkpoint replaced a final checkpoint.

The 26-layer model gained 0.88 percentage points over the start on each
seed. Descriptive 95% paired intervals were −0.78 to +2.55 and −0.78
to +2.64 points. Against the 12-layer continuation the intervals were
−0.69 to +2.06 and −0.98 to +2.16. These post-run diagnostics resample
questions 10,000 times within source. Both seeds use the same questions.
Neither the resampling nor a second seed establishes generalization.

## Calculations and factual answers

The arithmetic filter accepted bounded binary equations using exact
fractions and required the final line to match the last result. It checks
local arithmetic only. It cannot establish that the quantities came from
the question or that the right operations were chosen. Two generated
traces passed the arithmetic check across all six runs. Neither solved
its question. The only correct GSM8K result was one of 31 on the first
48-layer seed. Both 26-layer runs scored zero of 31 on GSM8K, one of 31
on MATH and one of 30 on TriviaQA. TabMWP rose from three of 31 to six
and four. Shorter outputs alone do not establish reasoning gains.

## Cost on this Mac

| Parameters | Step time total, seconds per seed | Training positions/s | Peak MLX MiB | Development answers/s | Mean correct per 100M parameters |
| --- | ---: | ---: | ---: | ---: | ---: |
| 97,539,072 | 31.7 / 30.0 | 3,400 / 3,645 | 3,081 / 3,081 | 43.3 / 42.0 | 447.5 |
| 196,651,008 | 74.4 / 64.5 | 1,450 / 1,696 | 4,898 / 4,898 | 14.2 / 26.3 | 225.3 |
| 352,398,336 | 124.8 / 132.1 | 865 / 828 | 7,992 / 8,004 | 14.7 / 11.1 | 118.1 |

Dividing the mean gain by measured training-step hours gives +291, +466
and −505 development answers per hour respectively. These noisy ratios
describe only the first 300 updates. They exclude inherited training,
evaluation and saving time and must not be extrapolated to a full hour.
The full study took 823.3 seconds. All 55 PowerWatch samples showed AC
power and normal thermals. System-wide GPU activity averaged 89.4%.
Concurrent CPU load varied and reached 100%. The minute monitor was
delayed once and the separate system report recovered after an interruption.
The longest gap between PowerWatch samples was 15.9 seconds. Different
output lengths and host load both affect throughput.

A useful follow-up would compare 12 and 26 layers under equal wall time
and explicitly rehearse choice and span objectives. The depth study used
only development questions. None of its checkpoints entered the new Qwen
comparison or became the default.

[Training and evaluation audit](depth.json) · [Paired diagnostics](diagnostic.json)
