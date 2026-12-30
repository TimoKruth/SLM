# Adapter evaluation record

## Before inference on the additional groups

The [protocol](LOCKED_ADAPTERS.md) and executable were both fixed at
`9b22069` before the draw. Preparation at 05:41–05:42 CET produced
816 distinct groups, with 496 ordinary generation prompts from six
sources and 320 option prompts from 20 sources. Only 16 SciQ items met
the generation criteria. Each of the other five generation sources
contributed 96. This targeted mixture differs from the earlier 464-item
comparison. There is no Qwen arm here.

**Order discrepancy recorded before the start.** The executable lists
the 8-bit short-only pass third and the FP32 dual-adapter pass fourth.
The protocol text lists these two in the opposite order. Keep the
original frozen plan and executable order. Each pass loads a fresh
model, uses identical prompt order, and contributes all questions.
The scoring contrasts refer to the named configurations. Avoid timing
comparisons between configurations. The other three positions, primary
comparison, scoring, budgets and retirement rule are unchanged.

Plan SHA256
`c4042d65447c02b6d57115d8fac7364236e04d2060af1fa07f95a3f68ff3cf5d`.
No model selection on this set. On the prior development suite the
[consistency adapter](consistency.json) lost seven correct answers and
increased sensitivity to order. It remains a research control. Only
the short-answer adapter has been exposed as an opt-in CLI option.

## Result after all five passes

**Short answers improved modestly on additional groups.** On the primary
FP32 comparison the adapter answered 69/496 correctly (13.9%), up from
58/496 (11.7%). It gained 15 questions and lost four. The paired change
was +2.22 percentage points, with a descriptive 95% bootstrap interval of
+0.61 to +4.03. Output length stops fell from 83 to zero and generated
tokens from 30,028 to 1,000. Stopping quickly can still produce a wrong
or empty answer.

| Generation source | Items | Shared FP32 | With short answers |
| --- | ---: | ---: | ---: |
| GoEmotions | 96 | 35 | 41 |
| GSM8K | 96 | 0 | 0 |
| MATH | 96 | 0 | 1 |
| SciQ | 16 | 0 | 0 |
| TabMWP | 96 | 21 | 25 |
| TriviaQA | 96 | 2 | 2 |

The three math sources together went from 21 to 26 correct out of 288
(+1.74 points, interval −0.35 to +4.17). GSM8K had shown a three-answer
gain on the earlier development questions. It did not repeat here. Most
of the overall improvement came from GoEmotions and TabMWP. This evidence
does not establish general mathematical reasoning.

### All prespecified configurations

| System | Generated / 496 | Options / 320 | Targeted total / 816 |
| --- | ---: | ---: | ---: |
| Shared FP32 | 58 | 146 | 204 |
| FP32 and short answers | 69 | 146 | 215 |
| 8-bit and short answers | 71 | 145 | 216 |
| FP32 and both adapters | 69 | 149 | 218 |
| 8-bit and both adapters | 71 | 149 | 220 |

Adding the order-consistency adapter to FP32 short answers gained eight
choices and lost five. The difference of +0.94 points on 320 options
had an interval of −1.25 to +3.13. Its earlier development regression
and this weak result leave the option adapter experimental.

Relative to the corresponding FP32 policy, 8-bit short answers gained
one of 816 overall (+0.12 points, interval −0.37 to +0.61). With both
adapters the difference was two of 816 (+0.25 points, interval 0 to
+0.61). The secondary comparisons are exploratory, with no multiple
comparison adjustment. Resampling kept source and route counts fixed.
Only one training seed per adapter was evaluated.

### Audit boundary

All 4,080 responses were present and passed route and unchanged-path
checks before the audit read the key and reproduced the draw. The
monitored run finished at 05:46:52 CET. All 13 PowerWatch samples showed
mains power and normal temperature. The [aggregate evidence](blind.json)
includes denominators, cutoffs, token counts, paired outcomes, model
hashes and the private journal digests.

The 816 groups are now retired. They came from familiar sources and
inherited formats. The stratified selection targets changed routes and
omits passage extraction. Do not rank systems by comparing these totals
with the 464-group or 1,021-item scores. No model was chosen or promoted
on this sample.
