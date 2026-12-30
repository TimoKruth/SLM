# When the option scorer disagrees with itself

**Treat order disagreement as a reason to check an answer.** On the 723
development questions with visible labels or options, the shared model
was correct on 316/587 when its two passes agreed and 47/136 when they
disagreed. Agreement still left 271 mistakes. The original prediction
uses the mean logits in the original coordinates.

This is an exploratory replay of the [nine-readout study](../learning-2026-12-30/SELECTION_RESULTS.md).
Use only its original and reverse passes for each of the three networks.
The original grader identified exactly one valid answer among the
rendered alternatives on every item. The 298 other routes are outside
this analysis. No weight, threshold policy or default answer was changed.

## Score gaps on the shared model

The margin is the difference of the largest and second-largest mean
logits. Ranges were selected after the earlier development study.
The uniform column sums one divided by the number of choices for each
question. It describes the question mix within a group.

| Gap | Correct | Rate | Expected uniform hits | Correct in second place |
| --- | ---: | ---: | ---: | ---: |
| Below 0.25 | 93/252 | 36.9% | 73.8 | 83 |
| 0.25 to below 1 | 101/231 | 43.7% | 78.2 | 75 |
| At least 1 | 169/240 | 70.4% | 105.4 | 54 |

The mix changes across rows. Of 240 wide gaps, 232 were on two- or
three-choice questions. Only five of the 184 four-choice questions had a
wide gap, with two correct. Among binary items the narrow and wide
groups scored 21/49 and 118/158. The gap cannot be interpreted as a
calibrated probability, especially on unfamiliar questions.

On disagreement, the runner-up was correct on 53 questions versus 47 for
the shared model's first pick. The direction reversed on both weight
averages. Raw mean scored 52 versus 40 for the runner-up, and the all-fit
mean scored 55 versus 48. These networks and questions overlap. There
is no reliable case here for automatically switching answers.

## How to verify

[Aggregate counts](aggregate.json) include question type, choice count
and intersections. Each expected count is stored in units of 1/840 to
avoid rounding fractions with two to eight choices. The public check
reconciles all group totals with the published parent. Private replay
checks score hashes, restores displayed order and enumerates the
original grader's supported answers without loading model weights.

```sh
python3 -S -m tools.choice_audit
.venv/bin/python -m tools.choice_audit --replay
```

The [optional local output](../../CHAT.md#choice-review) exposes the
margin, original indices and stability on reversal for inspection.
The saved-score replay concerns FP32. Numerical behavior can differ
with other representations.
