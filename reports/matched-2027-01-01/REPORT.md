# Does doubling the model size help at 100 million tokens?

**No clear advantage emerged for 197M.** It answered three more questions
correctly under each scoring method. With four choices, uniform guessing
would average 25% or 367 correct. Both models ranked options close to that
level. Keep the 98M default. These results leave room for a modest effect
in either direction and do not establish equivalence.

## Paired results

Both FP32 decoders saw the same 1,468 questions in the same order with
identical prompt formatting. The two rows reuse those questions. They
are separate ways to score a single sample.

| Method | 98M correct | 197M correct | 197M minus 98M | Paired 95% interval |
| --- | ---: | ---: | ---: | ---: |
| Rank displayed answer texts | 374 (25.48%) | 377 (25.68%) | +0.20 pp | −2.38 to +2.73 pp |
| Generate an answer greedily | 183 (12.47%) | 186 (12.67%) | +0.20 pp | −1.84 to +2.18 pp |

With ranking, both models answered 196 correctly and missed 913. Only
98M was correct on 178 and only 197M on 181. For generation these counts
were 67, 1,166, 116 and 119 respectively. Greedy answers had to match one
choice or its letter. The 98M model gave 797 invalid or capped outputs
including 18 length stops. The 197M model gave 742 including 10 length
stops. These count as misses. This strict measure reflects formatting and
answer selection together. Ranking uses the mean conditional log probability
of the visible answer text including its end token.

The equally weighted mean across 18 subjects was 29.36% for 98M versus
23.81% for 197M on ranking, and 11.36% versus 12.18% on generation. The
ranking mean is sensitive to small subjects. After the overlap exclusions
only one moral scenarios question remained, answered correctly by 98M alone.
That single question contributes 5.56 percentage points to the gap in the
subject average. It carries the same subject weight as 150 professional law
questions. The pooled result is primary. See the [complete tables](aggregate.json)
for both methods, subject sizes and model-specific hit counts.

## Identical development batches

Across the same 124 packed sequences and 16,997 reference answer tokens,
mean per-source answer loss was **1.48668 for 98M and 1.50127 for 197M**
in nats, lower being better. These 31 sources repeat the development
diagnostic from the first round. The larger model improved from 1.63708
at its last first-round check at 52.04M tokens, fulfilling the
[continuation hypothesis](../hundred-2027-01-01/PROTOCOL.md).
That improvement does not show a benefit over the smaller model at equal
exposure. These measurements supersede interpolation for the 100M comparison.

## Scope, timing and verification

The September snapshot has 97,536,768 parameters and 100,000,715 training
tokens. The [new checkpoint](../hundred-2027-01-01/REPORT.md) has
196,648,704 parameters and 100,001,612 tokens. Both were trained from scratch
with the same tokenizer and optimizer schedule. The candidate had additional
record exclusions. This comparison uses one training seed and one private
MMLU subset from subjects unused by the two previous external comparisons.
It is not an official MMLU score. Lexical screening cannot guarantee that no
related facts were seen in training. The 10,000 paired within-subject bootstrap
draws quantify question sampling variability conditional on these endpoints.
They cannot capture seed variation or all dependencies among questions.

The [registered procedure](PROTOCOL.md) ran on 1 January 2027 from 15:40:37
to 15:45:16 CET, within one hour. All 2,936 predictions per method were
saved across the two models before grading. The 98M combined prediction pass
took 89.3 seconds and 197M took 166.4 seconds, about 1.86 times as long.
This includes both scoring methods, output length, journal writes and power
checks. Charge held at 62% throughout. All 19 PowerWatch samples showed
AC and normal thermal pressure. Fixed order and shared hardware limit timing comparisons. No Qwen,
model swap, tuning, retries or budget extensions occurred.

The [frozen inventory](preparation.json) lists the recipe and endpoint digests.
Reproduce the CPU audit with `.venv/bin/python -m tools.hundred_report matched`
on the research Mac. This verifies the draw, inputs, journal seals, counts,
loss denominators and grading. Private examples and weights stay local.
All 1,468 questions are retired. Use the [expanded exclusion helper](../../fastcycle/retired_matched.py)
for new comparisons.
