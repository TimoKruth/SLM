# Training against the strongest wrong choice

On 2 January 2027 the 98M joint ranker lost five correct answers after
training against its strongest distractor. Keep the existing default. The
351M continuation met its separate language-loss rule for further work.
Neither accuracy change excludes zero, and this experiment included no
Qwen or confirmation evaluation.

## Paired development results

| Model | Initial | Final | Gained / lost | Change in percentage points | Paired 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: |
| 98M joint parent | 99/302 (32.8%) | 94/302 (31.1%) | 26 / 31 | −1.66 | −6.62 to +3.31 |
| 351M continuation | 63/302 (20.9%) | 79/302 (26.2%) | 59 / 43 | +5.30 | −0.99 to +11.59 |

All four prediction journals were sealed before scoring. The fresh panel
contained 223 four-way, 78 five-way and one eight-way question, with 71.475
correct expected from uniform random selection. The two orderings of a
question contributed a single decision. Of the seven sources, four supplied
64 questions each and QASC supplied just one. All 302 groups are retired.
See [source tables and replay evidence](aggregate.json) for the full counts.

The intervals use 10,000 paired bootstrap draws within source, with one
training seed. They do not measure variation across training runs. The
models had different training histories, rates and objectives. These
observations cannot establish a size effect, superiority of an objective,
general factual recall or equivalence to a larger reference. The earlier
[tandem panel](../tandem-2027-01-01/REPORT.md) contained other questions.

## Training and decision

| Model | Synchronized seconds | Share | New updates | New counted tokens | Tokens per active second | Macro answer loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 98M | 900.119 | 50.0026% | 3,624 | 5,441,264 | 6,045 | 1.66657 → 1.46789 |
| 351M | 900.026 | 49.9974% | 1,054 | 1,742,845 | 1,936 | 3.53749 → 3.34712 |

Both tracks sampled all 47 training sources. Counts include shifted language
tokens and nonpadding inputs for both orders of choice batches, including
repeated exposures. The worker gave each next update to the model with
less measured training time. Energy was measured only at the system level.

* **98M** started from the original joint parent. Averaging the two logit
  vectors before cross entropy and penalizing the strongest rival did not
  pass the primary accuracy rule. Loss fell on 28 of 31 diagnostic sources.
  A language-loss improvement alone cannot advance this update.
* **351M** restored checkpoint 2,108, AdamW, both sampling streams and the
  cumulative schedule. Its initial diagnostic matched the previous endpoint.
  Macro answer loss fell 5.38%, exceeding the required 2% reduction, with
  decreases on 26 of 31 sources. Checkpoint 3,162 contains 5,265,894
  cumulative counted tokens. It qualifies for a separately planned
  continuation. The descriptive 16-answer increase needs replication.

The same 16,471 answer tokens were used for each monitoring measurement.
The [preflight](PREFLIGHT.md) documents diagnostic exclusions and the CPU
gradient issue corrected before launch. The explicit pair dimension also
applies to the 351M consistency penalty. The effect of the prior strided
implementation on earlier GPU updates is unknown. The objectives and
decisions followed the [registered protocol](PROTOCOL.md).

## Power and verification

Training and evaluation ran from 01:27:32 to 02:11:13 CET in 2,621.843
seconds, inside the 4,200-second budget. All 175 PowerWatch samples showed
AC power and normal thermals. System GPU utilization averaged 75.31%.
The guard paced 176 of 252 checks and charge moved from 100% to 92%.
No retry, extension or model promotion occurred.

The private CPU replay rebuilt the panel and diagnostic exclusions, verified
all 4,678 allocation and sampling decisions, checked checkpoint and optimizer
contents, matched both RNG states, and recomputed the sealed scores. Run
`.venv/bin/python -m tools.rival_report` on the original workstation.
Use `python3 -S -m tools.rival_evidence` to check the published aggregates
without private data.
