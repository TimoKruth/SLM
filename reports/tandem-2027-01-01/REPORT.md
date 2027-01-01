# Equal GPU time for a continued 98M model and a new 351M model

On 1 January 2027, each model received 30 minutes of synchronized training.
The 98M model gained eight correct answers on 356 development questions.
The uncertainty interval includes a regression, so the update did not pass
its advancement rule. The new 351M model learned to predict answer tokens
and passed its checkpoint and loss requirements for further training.
It still ranked choices close to chance.

## Results

| Track | Initial correct | Final correct | Gained / lost | Change in percentage points | Paired 95% interval | Macro answer loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 98M continued | 103 | 111 (31.2%) | 45 / 37 | +2.25 | −2.53 to +7.30 | 1.667 → 1.445 |
| 351M random start | 72 | 82 (23.0%) | 64 / 54 | +2.81 | −2.81 to +8.71 | 9.872 → 3.537 |

Both endpoints ranked each question in its original and reversed order.
All questions were scored after the four prediction files were sealed.
Uniform random selection would yield 78.2 correct in expectation across
212 four-way, 96 five-way and 48 eight-way questions. The intervals use
10,000 paired resamples within source. They cover question sampling only.

The language diagnostic used the same 16,471 answer tokens across 31
sources for all four measurements. Mean loss fell on 28 sources for 98M
and all 31 for 351M. This measures prediction given preceding correct
tokens. Free generation and factual generalization remain open. The
diagnostic pool excluded 561 rows associated with the ranking panel.
The panel is now retired. See the [source tables and hashes](aggregate.json)
and [selection counts](preparation.json).

## Training and power

| Track | Parameters | Active seconds | Share | Updates | Counted tokens | Tokens per active second |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 98M | 97,539,072 | 1,800.114 | 49.9994% | 7,317 | 10,997,720 | 6,109 |
| 351M | 350,806,016 | 1,800.158 | 50.0006% | 2,108 | 3,523,049 | 1,957 |

The worker alternated updates under one lease and measured dispatch through
synchronization. Both models sampled all 47 training sources. Token counts
combine shifted language targets with non-padding choice inputs, including
the two orders. They include repeated exposures. The initial weights,
learning rate and mix of objectives differ, so this experiment cannot
identify a causal effect of model size.

The run took 87 minutes between 20:50:37 and 22:17:39 CET, within its
two-hour cap. All 348 PowerWatch samples showed mains and normal thermals.
Mean system GPU utilization was 75.51%. The battery guard paced 377 of
503 checks. Its readings went from 100% to 83%. A system reading shortly
after completion showed 82% and charging. The time split cannot establish
a split of electrical energy.

## Decision and verification

Keep the existing default. The 351M endpoint qualifies for another training
stage. Its early loss decline alone gives no basis to claim superiority.
No Qwen inference or confirmation scoring took place. The
[previous paired Qwen study](../gap-2026-12-30/REPORT.md) used different
questions and scoring conditions. Its percentages cannot be compared
directly with these.

The [protocol](PROTOCOL.md) was registered before training. Run
`.venv/bin/python -m tools.tandem_report` on the original workstation for
a CPU replay of the timing decisions, sampling streams, final optimizer
and weight checks, fixed diagnostic counts and scoring. Run
`python3 -S -m tools.tandem_evidence` to validate the public aggregate.
