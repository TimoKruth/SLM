# Pooling option text did not improve selection

31 December 2026, 15:39:08–16:12:52 CET · [Protocol](PROTOCOL.md) ·
[Aggregate with source counts](aggregate.json)

**Keep the shared head.** The mean of two neural corrections solved
357 of 723 reused development questions versus 363 for the control.
It gained one on smaller answer sets and lost seven on larger ones.
This failed the minimum improvement, subgroup and individual-seed rules.
The CPU control reproduced every decision from the stored earlier logits.
This establishes agreement of winners on these items only.

| Subset | Policy | Correct | Changed | Wins | Losses | Difference in points (95% interval) |
|---|---|---:|---:|---:|---:|---:|
| All 723 | Control | 363 | – | – | – | – |
| | Seed 1 | 363 | 166 | 58 | 58 | 0.00 [−2.77, 2.91] |
| | Seed 2 | 354 | 163 | 56 | 65 | −1.25 [−4.15, 1.66] |
| | Mean | 357 | 152 | 52 | 58 | −0.83 [−3.60, 1.94] |
| 446 with 2–3 options | Control | 259 | – | – | – | – |
| | Seed 1 | 264 | 73 | 37 | 32 | +1.12 [−2.47, 4.71] |
| | Seed 2 | 261 | 74 | 36 | 34 | +0.45 [−3.14, 4.04] |
| | Mean | 260 | 69 | 34 | 33 | +0.22 [−3.36, 3.81] |
| 277 with 4+ options | Control | 104 | – | – | – | – |
| | Seed 1 | 99 | 93 | 21 | 26 | −1.81 [−6.86, 2.89] |
| | Seed 2 | 93 | 89 | 20 | 31 | −3.97 [−9.03, 0.72] |
| | Mean | 97 | 83 | 18 | 25 | −2.53 [−7.22, 2.17] |

Changed answers can include switches between two wrong options.
The 10,000 paired resamples within source describe uncertainty
conditional on these fits. The two seeds share training and evaluation
items. Each source used a single answer-set size. Neither the repeated
pattern here and in the [lexical screen](../lexical-2026-12-31/REPORT.md)
nor the intervals establish a causal effect of answer-set size. The
other 298 routes were excluded. There was no new comparison with Qwen.

## Work and verification

Training used 23,943 examples from 27 sources. Each 147,520-parameter
head completed 1,125 updates in three epochs. Loss fell from 0.863 to
0.834 and 0.863 to 0.836. Encoding both orders of the training and
development questions consumed 4,733,332 nonpadding tokens. The CPU
spent 1,928.39 seconds preparing training features and 81.09 seconds
preparing evaluation features. Fitting the two heads took 1.59 and
1.39 seconds after encoding. Full elapsed time was 2,023.98 seconds.
Frozen features accounted for nearly all of the cost.

All 135 PowerWatch samples showed AC and normal thermal state. Charge
rose from 55% to 67% without a pacing delay. Mean system CPU and GPU
readings were 27.43% and 89.24%, including unrelated work. The private
audit verifies the frozen inputs, caches, training order, saved weights,
decisions and grades. It does not rerun the encoder or optimizer.

```sh
python3 -S -m tools.day_evidence context
.venv/bin/python -m tools.day_evidence context --replay
```
