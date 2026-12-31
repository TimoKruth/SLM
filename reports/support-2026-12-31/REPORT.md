# Five extra answers on a separate external sample

31 December 2026, 16:26:06–16:28:48 CET · [Protocol](PROTOCOL.md) ·
[Aggregate with per-subject counts, coefficients and timing](aggregate.json)

**The retrieval-assisted SLM scored 259/923 versus 254/923 for the
shared SLM.** Both required paired intervals included zero. The result
does not establish an accuracy improvement. Keep the default unchanged.
This sample is retired from further tests, training and tuning.

| Policy | Correct | Accuracy | Wins vs shared | Losses | Difference, points (95% interval) |
|---|---:|---:|---:|---:|---:|
| Shared SLM | 254 | 27.52% | – | – | – |
| SLM + option priors | 254 | 27.52% | 22 | 22 | 0.00 [−1.41, 1.41] |
| Independent evidence scorer | 256 | 27.74% | 161 | 159 | +0.22 [−3.58, 3.90] |
| SLM + evidence | 259 | 28.06% | 34 | 29 | +0.54 [−1.08, 2.28] |

The independent scorer uses the same ten training-derived features,
with no neural logits. The prior correction uses only the first four
features, based on the length and frequency of option words. Relative
to that correction, adding retrieved evidence gained 15 and lost ten,
+0.54 points [−0.43, 1.63]. Giving each subject equal weight yielded
+0.56 points versus the shared model. The two comparisons were specified
before sampling. Intervals use 10,000 paired resamples within subject
conditional on these policies, subject choices and training records.

## Coverage and independence

The 12 subjects differ from the earlier 12-subject external study.
The selection scan checked 2,343,583 training, 87,272 development and
85,129 confirmation prompts. Sixteen candidates shared a run of 12
words with the corpus. After those exclusions and within-draw filtering,
the sample ranged from 34 to 100 questions per subject. The 100-item
cap, input length, parsing and overlap checks change the subject mix.
They cannot establish semantic independence. Random guessing has an
expected accuracy of 25% on four choices. This is a local sample of
MMLU, not an official score. Qwen did not participate.

The source file and code were locked before drawing. The public audit
includes the selection digest. The worker saved the fitted weights
before reading the external requests. It saved both order scores and
all policies' decisions before grading. The audit reconstructed the
draw and checked that every decision was reproducible from the fitted
weights and saved features before accessing the selected labels.
The new [exclusion helper](../../fastcycle/retired_external.py) checks
both external request lists without loading keys.

## Resources and verification

The training-only index contained 444,384 deduplicated windows and
253,679 terms across eight sources. The three scorers used 8,205
training questions with at least four choices. They took 2–3 full
Newton steps each. Indexing took 49.44 seconds, training feature
extraction 8.59 seconds, fitting 0.09 seconds, external features 2.98
seconds and neural inference including model loading 90.97 seconds.
The full monitored CPU attempt took 162.04 seconds. Sampling and
post-run audit are separate. All 11 PowerWatch observations were on
AC with normal thermals. Charge rose from 72% to 73%. Machine-wide
CPU and GPU averages were 25.91% and 89.45%, including other work.

```sh
python3 -S -m tools.day_evidence support
.venv/bin/python -m tools.day_evidence support --replay
.venv/bin/python -m fastcycle.retired_external
```
