# Shared answers gave no clear improvement on natural questions

On 2 January 2027, 98M answered three more questions correctly after
training. Options alone yielded six more hits. The result gives no clear
evidence of better use of the question. Keep the original joint parent for
98M research. The 351M checkpoint narrowly qualified for further language
training while losing 15 hits on ranking. Neither model qualifies for
adoption. This study did not evaluate Qwen or use confirmation for selection.

## Paired development results

| Model | Initial | Final | Gained / lost | Change in percentage points | Paired 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: |
| 98M | 67/256 (26.2%) | 70/256 (27.3%) | 35 / 32 | +1.17 | −5.08 to +7.42 |
| 351M | 77/256 (30.1%) | 62/256 (24.2%) | 39 / 54 | −5.86 | −13.28 to +1.56 |

Each source contributed 64 distinct groups. All 256 groups are retired.
The test retained the original distractors. We averaged original and
reversed order logits in the original coordinates and sealed four full and
four empty journals before scoring. The paired within-source bootstrap used
10,000 resamples. Both intervals include zero. They address item sampling
with one training seed and four sources. The two models have different
training histories and objectives, so their scores cannot isolate size.

| Source | 98M initial → final | 351M initial → final |
| --- | ---: | ---: |
| AQuA-RAT | 17 → 14 | 17 → 10 |
| LogiQA | 15 → 17 | 22 → 18 |
| MedQA | 13 → 20 | 18 → 19 |
| RACE | 22 → 19 | 20 → 15 |

| Model | Options alone, hits | Full minus empty, hits | Mean maximum probability on empty questions |
| --- | ---: | ---: | ---: |
| 98M | 67 → 73 | 0 → −3 | 30.49% → 35.53% |
| 351M | 75 → 77 | +2 → −15 | 24.02% → 23.96% |

The empty controls are descriptive. No empty score changed a decision.
Uniform guessing averages 60.8 hits on 192 four-way and 64 five-way items.
Aggregates cannot show whether individual decisions ignored the stem.

## Training and decision

| Track | Synchronized seconds | Share | New updates | New counted tokens | Tokens per active second | Macro answer loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 98M | 600.196 | 49.9981% | 2,415 | 3,606,719 | 6,009 | 1.66657 → 1.50040 |
| 351M | 600.243 | 50.0019% | 706 | 1,177,732 | 1,962 | 3.26357 → 3.19779 |

Both tracks sampled all 47 sources. Counts include shifted language tokens
and nonpadding choice inputs with repeats. Time covers dispatch through
synchronization. It excludes evaluation, batching, pacing and checkpoint
writes. Energy per track was not measured.

* **98M** started from the original joint weights with fresh AdamW. The
  9,558 eligible quartets across eight sources supplied 6,844 question
  presentations in 603 matching updates. The other updates comprised
  604 natural choice and 1,208 language batches. Loss fell 9.97% with
  improvements on 29 of 31 diagnostic sources. The primary accuracy
  criterion failed. Recombined answers can introduce easy topic cues
  or ambiguous negatives. The experiment cannot separate the effects
  of the loss and this change in distractors.
* **351M** restored blank step 3,866 including optimizer and both RNGs.
  Its starting loss matched the prior endpoint. Loss improved on 24 of
  31 sources and fell 2.0156% overall, just above the 2% requirement.
  Step 4,572 at 7,609,230 cumulative tokens qualifies for further
  research. The repeated diagnostic covers 16,471 answer tokens.
  It cannot establish better question answering.

A useful next test would retain natural distractors and train on questions
where the supplied passage determines the answer. Measure whether replacing
that passage changes the prediction appropriately on fresh groups. Reserve
remaining natural questions for transfer testing. The smallest source had
164 eligible groups before this draw.

## Operations and verification

The [preregistered run](PROTOCOL.md) completed 07:27:15–08:00:54 CET in
2,018.74 seconds under its 3,000-second cap. All 135 PowerWatch samples
showed AC and normal thermals. System GPU use averaged 69.33%. The battery
fell from 100% to 97% despite AC. The guard paced 168 of 192 checks. The
Mac was charging again after completion. No retry, extension or model
promotion occurred.

The [preparation receipt](preparation.json) covers the panel and 249
frozen inputs. The [aggregate](aggregate.json) records sealed results,
losses, counters and hashes. The local CPU audit reconstructed the panel,
matching pool and all 3,121 scheduling and sampling decisions, checked
checkpoint files, optimizer moments and both RNG states, and recomputed
scores from the sealed journals. Run `.venv/bin/python -m tools.switch_report`
on the original workstation and `python3 -S -m tools.switch_evidence`
to verify public arithmetic.
