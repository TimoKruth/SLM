# Lower confidence without the question did not improve ranking

On 2 January 2027 the 98M model gave up 11 correct answers on 384 fresh
development questions after training with an empty-question control.
Keep the original default. The 351M model passed its separate language-loss
criterion for more training. Its full-question accuracy stayed near chance.
Neither ranking change excludes zero, and this experiment included no
Qwen or confirmation evaluation.

## Did the models benefit from seeing the question?

| Model and endpoint | Full question | Options alone | Full minus empty | Mean maximum probability on empty inputs |
| --- | ---: | ---: | ---: | ---: |
| 98M original joint parent | 138 | 97 | +41 | 30.85% |
| 98M after training | 127 | 119 | +8 | 24.72% |
| 351M starting checkpoint | 85 | 95 | −10 | 24.21% |
| 351M after training | 94 | 112 | −18 | 24.05% |

Each row uses the same 384 items. The empty controls retain option text
and remove the stem. They can still carry information about the likely
answer. A uniformly random choice would average 91.2 correct, with a mean
maximum probability of 23.75% across 288 four-way and 96 five-way items.

The 98M training penalty moved empty-view probabilities toward uniform,
yet the empty-view top choice was correct more often. Close probabilities
can still produce a consistent ordering. Lower confidence alone is a poor
proxy for using the question. The 351M model answered 18 fewer items
correctly with the question present at the end. These differences are
descriptive controls. Neither model used the empty scores to choose answers.

## Primary paired ranking results

| Model | Initial | Final | Gained / lost | Change in percentage points | Paired 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: |
| 98M | 138/384 (35.9%) | 127/384 (33.1%) | 34 / 45 | −2.86 | −7.55 to +1.82 |
| 351M | 85/384 (22.1%) | 94/384 (24.5%) | 77 / 68 | +2.34 | −3.65 to +8.33 |

The [registered draw](PROTOCOL.md) contained 96 distinct groups per source
from AQuA-RAT, LogiQA, MedQA and RACE. The 98M model lost two, one, two
and six net hits respectively. The 351M changes were −2, +6, +6 and −1.
The four full and four empty journals were sealed before grading. Each
decision uses the mean of two aligned orderings. Within-source paired
bootstrap intervals use 10,000 resamples. They cover question sampling,
with one training seed and four sources. The different starting points
and objectives prevent a size-effect claim. The earlier experiments used
different panels. All 384 new groups are retired.

## Compute and decision

| Track | Synchronized seconds | Share | New updates | New counted tokens | Tokens per active second | Macro answer loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 98M | 600.168 | 49.9919% | 2,419 | 3,172,295 | 5,286 | 1.66657 → 1.49468 |
| 351M | 600.361 | 50.0081% | 704 | 1,165,604 | 1,942 | 3.34712 → 3.26357 |

Both sampled all 47 training sources. Counts include shifted language tokens
and nonpadding input tokens for both choice views, including repetitions.
The time split measures dispatch through synchronization, excluding data
preparation, pacing, evaluation and checkpoint writes. Electrical energy
per model was not measured.

* **98M** started from the original joint parent with new AdamW. Diagnostic
  loss improved on 27 of 31 sources. Its primary accuracy criterion failed.
  The intervention also replaced the second full ordering with the empty
  view, so this experiment cannot isolate the effect of the penalty.
* **351M** restored the rival weights, optimizer and both RNG states at
  step 3,162. Its initial diagnostic matched the previous endpoint. Loss
  fell 2.496% overall and decreased on 25 of 31 sources. Checkpoint 3,866
  with 6,431,498 cumulative tokens qualifies for further planned training.
  This repeated diagnostic uses 16,471 answer tokens and cannot establish
  factual recall, generalization or parity.

## Operations and replay

The run completed between 04:28:44 and 05:00:56 CET in 1,932.057 seconds
within the 3,000-second cap. All 129 PowerWatch samples showed mains and
normal thermals. System GPU use averaged 71.2%. Charge fell from 100% to
96%. The guard paced 146 of 185 checks. No retry, extension or promotion
occurred.

The [preparation receipt](preparation.json) records capacity and exclusions.
The [aggregate](aggregate.json) contains both controls, per-source scores,
losses, counters and hashes. The private CPU replay rebuilt the panel,
verified all 3,123 scheduling and sampling decisions, final optimizer and
checkpoint contents, RNG states and sealed scores. Run
`.venv/bin/python -m tools.blank_report` on the original workstation and
`python3 -S -m tools.blank_evidence` to validate the public arithmetic.
