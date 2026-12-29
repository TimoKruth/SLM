# Does the improvement transfer?

**Keep the September checkpoint.** The new training run scored 56/520,
one fewer than the original. Assistance raised the original to 119/520,
mostly by returning valid options and solving two types of structured
questions. The gap to the local Qwen models remains large.

All five systems answered the same 520 newly assembled questions once.
Each of 13 families contributes 20 pairs. The correct answer changes
between the two questions in a pair. A system earns a pair only by
answering both correctly. The exam is now retired.

| System | Correct / 520 | Accuracy | Both / 260 | Choice / 360 | Open / 160 | Cutoffs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| September SLM | 57 | 11.0% | 1 | 53 | 4 | 10 |
| Retrained SLM | 56 | 10.8% | 1 | 53 | 3 | 6 |
| Assisted September SLM | 119 | 22.9% | 16 | 95 | 24 | 12 |
| Qwen 3.8 27B | 508 | 97.7% | 252 | 360 | 148 | 0 |
| Qwen 4 35B-A3B | 499 | 96.0% | 244 | 349 | 150 | 0 |

## What changed

- **Training.** The candidate gained 14 answers and lost 15. The difference
  was −0.19 percentage points, with a descriptive 95% paired bootstrap
  interval from −2.12 to +1.73. On the separate development diagnostic
  it gained 69 and lost 79, falling from 293 to 283 of 1,021 scored items.
  These data give no evidence of improved transfer. The candidate was
  evaluated at the planned endpoint and remains separate.
- **Assistance.** The system gained 80 answers and lost 18 compared with the
  original, a net +11.92 points (interval +8.46 to +15.58). It returned
  360 valid choices versus 205 for the original. Choice accuracy rose by 42
  answers, but 95/360 is close to the 90 expected from uniform guessing.
  Improving response validity alone can move the total considerably.
- **Open answers.** The table and year helpers each answered 10 correctly.
  The original missed all 20. Both systems got four of the remaining 140
  open questions right. The helpers account for 10 of the 16 complete pairs.
  The assisted system scored zero on multilingual reading and program
  tracing. A next training study should test copying, evidence selection
  and responding to changed inputs on new development examples.

## Correct answers by family

Each row has 40 questions. The two Qwen columns use local quantized models
with thinking disabled.

| Family | Original | Retrained | Assisted | Qwen 3.8 | Qwen 4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Commonsense and social | 3 | 3 | 9 | 40 | 40 |
| Dialogue | 9 | 11 | 15 | 40 | 40 |
| Entailment | 8 | 4 | 8 | 40 | 40 |
| Factual knowledge | 6 | 7 | 11 | 40 | 40 |
| Language meaning | 3 | 2 | 10 | 40 | 39 |
| Logical reasoning | 12 | 11 | 10 | 40 | 36 |
| Mathematics | 0 | 0 | 10 | 31 | 35 |
| Medical knowledge | 7 | 7 | 13 | 40 | 38 |
| Multilingual reading | 0 | 0 | 0 | 40 | 40 |
| Programming and queries | 0 | 0 | 0 | 37 | 35 |
| Reading and extraction | 4 | 3 | 14 | 40 | 40 |
| Science and causality | 4 | 6 | 10 | 40 | 39 |
| Summary selection | 1 | 2 | 9 | 40 | 37 |

## What the experiment can establish

The pilot's 43 graded questions and nine ungraded questions were excluded.
No test results were available for selecting the checkpoint, generation
policy or grader. The new synthetic panel uses 200 questions from authored
association banks and 320 from randomized scenarios. A normalized comparison
of full requests, question bodies and stems against 2,515,984 Fresh47 record
prompts found no exact match. The [training reconstruction](lineage.json)
verified all 8,000 draws and found zero shared groups or prompt-answer
pairs with development or confirmation data.

The facts and some formats can still be familiar. We cannot inspect Qwen
pretraining data. The helper formats were known when the questions were
designed. Multiple pairs reuse a template, and the 10,000 bootstrap draws
resample pairs within families, so the intervals describe this panel only.
Short tracing and summary recognition give no evidence of executable code
quality or factual summarization. The new scores cannot be compared directly
with the pilot to quantify overfitting. A different seed on these templates
would not be an independent replication.

## Execution and audit

The 97.54M-parameter continuation completed 1,000 FP32 updates on 1,070,615
nonpadding next-token positions with 126,365 supervised targets. Training
took 249.3 seconds (4,294 nonpadding positions/s), 254.3 seconds including
checks. The three SLM passes plus development ran in 156.9 seconds. Qwen 3.8
took 541.6 seconds and Qwen 4 took 256.8 seconds including startup and checks.
The [Qwen 4 inventory correction](INVENTORY.md) followed a zero-request
preflight failure. The original time limit held. Every actual inference
pass completed once. All four monitored runs stayed on AC with normal
thermals. The minute monitor detected system-wide swap activity during
Qwen 4. Treat the timings as observations of this Mac under load.

All systems received the same visible requests in the same order with 256
output tokens available. Native tokenizers, model wrappers and context sizes
differ. The assisted arm uses its question adapter, option likelihoods and
local helpers. Truncations count as misses. Two complete score replays were
byte-identical. No new weights were adopted.

[Training recipe](TRAINING.md) · [Evaluation protocol](PROTOCOL.md) ·
[Aggregate evidence](aggregate.json) · [Read-only audit](../../OPERATIONS.md#transfer-study-and-evaluation-boundaries)
