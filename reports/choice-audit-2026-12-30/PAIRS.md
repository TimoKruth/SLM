# How much does the question mix explain?

31 December 2026, 00:06–00:07 CET · Exploratory replay of the
[choice review](REPORT.md) on the same 723 development questions.

**A large gap offers little reassurance on questions with four or more
options.** For the shared model, a correct answer had the larger gap
in 52.65% of comparisons with a wrong answer from the same source
and with the same number of options. The corresponding rate on
two- and three-option questions was 62.35%. The difference helps
explain why the pooled result looks stronger.

## What was measured

For each network, pair every correct response with every incorrect
response, first across all questions, then only within the same source
and option count. A comparison scores one if the correct response has
a larger margin, half on ties and zero otherwise. The mean is a
concordance rate, equivalent to ROC AUC in the pooled case. A value
of 50% means no separation. Apply the same rule to the binary indicator
that the winner stayed the same under order reversal. This analysis
uses no confidence threshold.

| Network | Pooled gap | Matched gap | Matched agreement | Matched pairs | Mean gap concordance across eligible groups |
| --- | ---: | ---: | ---: | ---: | ---: |
| Shared | 66.49% | 58.50% | 53.33% | 4,653 | 58.56% |
| Raw mean | 66.44% | 57.26% | 50.91% | 4,628 | 57.19% |
| All-fit mean | 65.54% | 57.74% | 51.09% | 4,690 | 59.95% |

| Network | 2–3 options | Matched pairs | 4–8 options | Matched pairs |
| --- | ---: | ---: | ---: | ---: |
| Shared | 62.35% | 2,805 | 52.65% | 1,848 |
| Raw mean | 59.76% | 2,791 | 53.46% | 1,837 |
| All-fit mean | 61.28% | 2,846 | 52.28% | 1,844 |

There were 446 questions with two or three options and 277 with four
or more. All 27 source groups had both hits and errors for Shared and
Raw mean. One three-question group lacked a contrasting outcome for
All-fit mean, leaving 720 questions across 26 groups. Every source in
this sample used a single option count. These data cannot isolate a
causal effect of adding options from a change of source.

The matched columns give equal weight to eligible pairs. The last
column in the first table gives each eligible group equal weight.
Many pairs share a question and all models share the tasks. Do not
treat the pair counts as independent sample sizes. The estimates
describe ranking on reused data. They do not predict the chance that
a particular answer is correct. Keep manual review optional. No new
inference, retraining, selection, switching or abstention.

## Reproduction

[Public counts](pairs.json) store wins and ties in that order. The
pair count for a group is hits times misses. The portable check links
the results to the [earlier audit](aggregate.json), reconciles source
and size totals, and checks pooled agreement counts and pair bounds.
Recreating the score comparisons themselves requires the local saved
scores and grading inputs.

```sh
python3 -S -m tools.choice_pairs
.venv/bin/python -m tools.choice_pairs --replay
```
