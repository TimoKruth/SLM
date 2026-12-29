# Four training variants on Fresh47 · 29 December 2026

**Keep checkpoint 0215720 as the default.** No variant qualified for a
longer run. Short-answer training improved responses when explicitly asked
for a short answer. With the original questions, all four arms scored
3/128 in math, and each modified arm produced more repetitive math cutoffs
than the control.

## Primary comparison · original prompts

Each row is a separate final checkpoint after 1,000 additional updates
from the same parent. A is the matched training control. The
[predeclared criteria](PROTOCOL.md) required more correct math answers,
fewer repetitive math cutoffs and no more than a one-percentage-point
loss in mean accuracy across the 34 scored non-math sources.

| Training arm | Correct / 1,064 | Math / 128 | Repetitive math cutoffs | Non-math mean | Valid choices / 393 |
| --- | ---: | ---: | ---: | ---: | ---: |
| A · continued training | 315 | 3 | 58 | 34.15% | 191 |
| B · short math targets | 326 | 3 | 60 | 35.24% | 198 |
| C · B plus short instructions | 315 | 3 | 63 | 33.76% | 196 |
| D · C plus double EOS weight | 315 | 3 | 63 | 33.76% | 195 |

B gained 14 correct answers and lost three against A on the same questions.
Its net gain came from entailment (+4), reading (+3), science (+3), language
meaning (+2) and commonsense (−1). All three interventions passed the
non-math guardrail. None passed either math requirement.

## Secondary comparison · revised prompts

| Arm | Correct / 1,064 | Math / 128 | Repetitive math cutoffs | Valid choices / 393 | Instruction overlaps |
| --- | ---: | ---: | ---: | ---: | ---: |
| A | 232 | 3 | 76 | 157 | 46 |
| B | 252 | 8 | 16 | 174 | 33 |
| C | 284 | 11 | 19 | 212 | 22 |
| D | 282 | 10 | 13 | 214 | 22 |

C had the largest secondary gain. It gained 111 and lost 59 against A.
D used identical training tokens to C and doubled the terminal stop-token
weight on 2,892 transformed records. Compared with C, D had six fewer
repetitive math cutoffs, seven more very short math misses and one fewer
correct math answer. Earlier stopping alone is a poor proxy for reasoning.

## Math detail

Each source column shows **correct answers / repetitive cutoffs** among
32 items. Short misses use at most two generated tokens and are a warning
indicator. They can include valid short guesses. No math answer was empty.

| Prompt | Arm | AQuA | GSM8K | MATH | TabMWP | All cutoffs | Short misses | Mean tokens |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | A | 0 / 24 | 0 / 8 | 0 / 26 | 3 / 0 | 58 | 14 | 141.2 |
| Original | B | 0 / 22 | 0 / 10 | 0 / 28 | 3 / 0 | 61 | 16 | 144.7 |
| Original | C | 0 / 24 | 0 / 10 | 0 / 29 | 3 / 0 | 63 | 16 | 146.7 |
| Original | D | 0 / 24 | 0 / 10 | 0 / 29 | 3 / 0 | 63 | 15 | 148.3 |
| Revised | A | 0 / 28 | 0 / 17 | 0 / 31 | 3 / 0 | 76 | 16 | 164.9 |
| Revised | B | 2 / 8 | 2 / 0 | 1 / 8 | 3 / 0 | 16 | 82 | 34.6 |
| Revised | C | 4 / 6 | 2 / 1 | 1 / 12 | 4 / 0 | 19 | 75 | 39.6 |
| Revised | D | 3 / 4 | 2 / 1 | 1 / 8 | 4 / 0 | 13 | 82 | 27.7 |

### Answer-format sensitivity

The original math questions often request an explanation. The shared policy
accepts bare answers or one marked final line. It can miss a correct answer
in a longer native solution. As a secondary check after the screen, replaying
the September native scorer on the original-prompt journals yielded 5, 4,
5 and 5 correct math answers for A through D. The conclusion about math
improvement held under both graders. Scores under different graders must
stay separate.

A useful next experiment would vary prompt wording independently of target
length. Keep the same brief answer targets across several compatible
question phrasings, and test the effect on unseen wording. Retain the
control and track very short wrong answers alongside repetitive cutoffs.
This is a research proposal. No additional training or promotion is implied.

## Verification and release

- The shared controller ran from 00:03:42 to 01:02:57 CET, 3,555.024 seconds
  within the authorized three hours. No retries or extensions occurred.
  Training predicted 1,824,532 tokens in A, 1,802,712 in B and 1,824,045
  each in C and D. All 4,000 updates and all four FP32 checkpoints passed
  the [audit](../../tools/screen_report.py).
- All eight passes completed, with 10,152 verified responses. Each pass
  included 1,269 tasks covering 46 sources and 13 families. HotpotQA lacks
  a direct holdout. The 205 externally graded tasks per pass remain outside
  accuracy denominators. Results describe one development seed with small,
  sometimes imbalanced source samples. No confirmation inference was run.
- Light monitoring completed for every phase. Admission recorded 31.53 GiB
  available RAM. All 237 PowerWatch samples showed mains power and normal
  thermals. Mean system CPU and GPU utilization were 30.13% and 76.97%.
  The largest interval between observations or run boundaries was 15.135 s.
- The [aggregate evidence](aggregate.json) includes per-source and per-family
  counts, matched outcomes, hashes, phase times and eligibility decisions.
  The [preparation record](preparation.json) lists sample and transformation
  counts. Weights, training batches, answers and process logs remain private.
- The published change covers research tooling and evidence. No model was
  deployed. The installed Ollama executable differs from the frozen historical
  Qwen plans. Use new verified plans for future comparisons.
