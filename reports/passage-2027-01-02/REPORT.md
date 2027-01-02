# Longer passage training hurt 98M answer selection

On 2 January 2027 the updated 98M model lost 19 correct answers on 256
fresh development questions. The paired 95% interval excludes zero.
Most of the decline had already occurred by the first measurement.
Reject this update and retain the original joint parent for research.
The 351M model qualified for further language training. Its ranking
change remains inconclusive. The default stays unchanged.

## Blinded learning curve

| Model | Initial | 600 s | 1,200 s | 1,850 s | Final gained / lost | Change in percentage points | Paired 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 98M | 89 | 72 | 72 | 70 | 24 / 43 | −7.42 | −13.67 to −1.17 |
| 351M | 61 | 55 | 70 | 58 | 38 / 41 | −1.17 | −7.81 to +5.47 |

Each column covers the same 256 distinct groups. All journals were saved
before grading. The 600 and 1,200 second readings are descriptive. Choosing
351M at 1,200 seconds would reverse the apparent direction of change.
Only the chronological endpoint was used for decisions. The paired bootstrap
used 10,000 resamples within source. Its intervals cover item sampling with
one training seed. Different initialization, training histories and objectives
prevent attributing differences to parameter count.

| Source, 64 each | 98M initial → final | 351M initial → final |
| --- | ---: | ---: |
| AQuA-RAT | 20 → 21 | 10 → 13 |
| LogiQA | 24 → 15 | 20 → 9 |
| MedQA | 18 → 15 | 15 → 15 |
| RACE | 27 → 19 | 16 → 21 |

We averaged logits across aligned original and reversed option orders.
With the question removed, 98M moved from 92 to 73 hits, three above
the full question at both endpoints. Mean maximum probability on empty
inputs rose from 30.64% to 34.38%. For 351M, empty hits rose from 59
to 75, with mean maximum probability rising from 23.96% to 24.78%.
These controls never changed answers. Uniform guessing averages 60.8
hits on the 192 four-way and 64 five-way items. The panel is retired.

## Compute and decision

| Model | Active seconds | Share | New steps | Counted tokens | Tokens per active second | Macro answer loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 98M | 1,850.018 | 49.9936% | 7,905 | 12,538,716 | 6,778 | 1.66657 → 1.46308 |
| 351M | 1,850.492 | 50.0064% | 2,206 | 3,675,558 | 1,986 | 3.19779 → 2.93976 |

Both tracks covered 47 sources. Counts include shifted language tokens
and nonpadding choice inputs with repeats. Timing covers dispatch through
synchronization. Batching, power delays, evaluation and checkpoint writes
are excluded from the split. Total training exposure was 16,214,274
tokens, compared with 4,784,451 in switch. The different task mixes,
panels and power conditions prevent a controlled speed comparison.

* 98M started with the original joint weights and fresh AdamW. It received
  13,340 question presentations over 1,976 matching updates drawn from
  11,611 training passages, 1,976 natural choice updates and 3,953 language
  updates. Diagnostic loss fell 12.21% and improved on 25 of 31 sources.
  This did not protect answer selection. The new data and longer duration
  changed together. Neither can be isolated as the cause. Stop this line
  of matching updates. Test preserving original behavior on natural items
  before allocating another long 98M fit.
* 351M resumed switch step 4,572 with Adam and both RNGs. Loss fell 8.07%
  and improved on 29 of 31 sources. Step 6,778 at 11,284,788 cumulative
  tokens passed the recovery and loss criteria for further training.
  The repeated 16,471-answer-token diagnostic cannot establish general
  capability. No Qwen or confirmation comparison was made.

## Verification and power

The [registered stage](PROTOCOL.md) ran 08:17:06–09:46:02 CET,
5,336.454 seconds inside the 7,200-second limit. AC and normal thermals
held for all 356 PowerWatch samples. Mean system GPU utilization was 76.13%.
The guard paced 358 of 511 checks. Charge fell from 98% to 82% despite AC.
Preserve battery recovery between stages. No retry or extension occurred.

The [receipt](preparation.json) freezes 271 inputs. The [aggregate](aggregate.json)
contains scores, exposure, timing, checkpoint and intermediate journal hashes.
Local CPU replay reconstructed the passage pool, draw, 10,111 synchronized
step decisions, optimizer state checks, both RNGs and grades. Run
`.venv/bin/python -m tools.passage_report` locally and
`python3 -S -m tools.passage_evidence` to check public arithmetic.
