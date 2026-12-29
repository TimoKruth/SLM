# Answer-only training did not close the gap

The new checkpoint F failed both criteria in the [protocol](PROTOCOL.md).
It got **5 of 43** graded pilot questions right and **312 of 1,064**
on the original development prompts. Keep the September checkpoint.
The model learned the requested final-line marker on all 43 graded pilot
items, but only nine of 17 choice answers named a displayed option. One
of those nine was correct.

| Same December pilot | Correct / 43 | F alone correct | Other model alone correct |
| --- | ---: | ---: | ---: |
| F | 5 | — | — |
| Original SLM | 6 | 3 | 4 |
| Qwen 3.8 | 23 | 2 | 20 |
| Qwen 4 | 25 | 2 | 22 |

The three [reference journals](../reference-pilot-2026-12-28/REPORT.md)
were replayed with matching hashes, questions and grades. Nine questions
required external grading. Qwen used different native context and output
limits. The matched sample is too small to establish parity.

## Full development check

F gained 81 answers and lost 84 against the [continued-training control
A](../screen-2026-12-29/REPORT.md). It returned valid options on 175/393
questions, down from 191. Repetitive cutoffs rose from 58 to 70. All
1,269 items were attempted, including the 52 pilot tasks. The development
pass used the screen grader and the original prompts. Its 205 unscored
items are outside the accuracy denominator. The 46 held-out sources cover
13 families. HotpotQA lacks a safe direct holdout.

## Training and timing

Starting from the 97,536,768-parameter September model, F made 1,000 FP32
updates on 16,471 sampled occurrences across all 47 sources. Only 1,463
occurrences received the pilot transformation. Space limits prevented it
on 5,734 selected occurrences. The optimizer supervised 195,372 answer
and EOS targets across 1,869,943 nonpadding prediction positions. Both
the target mask and formatting changed together.

| Pass | Output tokens | Seconds in evaluation loop | Output tokens/s | Median first token |
| --- | ---: | ---: | ---: | ---: |
| Pilot | 1,671 | 8.320 | 200.9 | 11.0 ms |
| Original | 42,260 | 218.314 | 193.6 | 11.2 ms |

First-token timing includes tokenization on a loaded model. Loop times
include grading and journal writes. The training loop took 421.582 s
at 4,436 input positions/s. AC power mode changed during training, so
timings cannot isolate the effect of sparse projection. The full run
took 656.304 of 2,400 seconds. All 43 PowerWatch samples showed mains
power and normal thermals. System-wide GPU activity averaged 88.21%.
The [audit](aggregate.json) verified the final weights, update counters,
light monitoring and both journals. No confirmation or adoption occurred.
