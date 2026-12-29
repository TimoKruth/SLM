# Paired arithmetic results · 29 December 2026

**None of the four checkpoints got both answers right on any of the
256 displayed pairs.** Keep the September model as the default. The
short-answer variants produced a number on every word problem, yet
together answered only one of those 512 requests correctly.

## What the models answered

The [protocol](PROTOCOL.md) changes one quantity while keeping the wording
fixed. Both answers have to be correct. The 128 underlying pairs each appear
as an equation and a word problem. Each checkpoint saw 512 individual
questions, divided equally among addition, subtraction, multiplication and
exact division.

| Checkpoint | Correct / 512 | Numeric answers | At token limit | Both right / 256 |
| --- | ---: | ---: | ---: | ---: |
| September default | 0 | 0 | 491 | 0 |
| A · ordinary continuation | 0 | 0 | 510 | 0 |
| B · fixed instruction | 3 | 323 | 16 | 0 |
| E · varied instructions | 2 | 313 | 58 | 0 |

All models scored zero on the stricter requirement of solving a pair in
both formats. E had no paired wins or losses against any comparator. The
constant control, given the most frequent result in advance, answered
22 individual questions correctly and solved no pairs. Exact arithmetic
solved all 256 pairs. These controls check the scoring rule.

The September checkpoint and A usually exhausted the 32-token allowance.
No remaining response met the numeric answer rule. Their scores describe
behavior under this short-answer constraint. They cannot establish what
the models could solve with more room to work. A truncated prefix earned
no credit, even when it looked numeric.

## Did the answer change correctly?

| Model and format | Correct / 256 | Two numbers / 128 pairs | Unchanged | Changed | Right direction |
| --- | ---: | ---: | ---: | ---: | ---: |
| B · equations | 2 | 19 | 8 | 11 | 8 |
| B · word problems | 1 | 128 | 44 | 84 | 55 |
| E · equations | 2 | 17 | 6 | 11 | 8 |
| E · word problems | 0 | 128 | 51 | 77 | 57 |

The last three columns count only pairs with two complete numeric answers.
A change in the right direction means the prediction increased or decreased
as expected, regardless of magnitude. B answered one multiplication and
two division questions correctly. E answered one multiplication and one
division question correctly. B had 320 wrong answers of at most two tokens
and E had 311. The [aggregate evidence](aggregate.json) includes the
per-operation and per-format counts.

### Exploratory check of repeated input numbers

On the word problems, B returned one of the two supplied numbers on
**198/256** questions and E on **205/256**. On the equations, the corresponding
counts were 37 of 67 numeric answers and 29 of 57. Every such match is
wrong by construction. If both supplied numbers were equal, a match counted
once. This pattern is consistent with copying a number from the question.
It does not establish how the model arrived at that answer.

This [additional analysis](../../tools/arithmetic_operands.py) followed the
primary audit. It uses the same verified responses and scoring rules.
[Operand counts](operands.json) are separate from the predeclared endpoints.

## Verification and limits

The [frozen plan](preparation.json) ran from 21:04:22 to 21:07:02 CET
in 159.742 seconds of a shared 600-second cap. The [audit](../../OPERATIONS.md#paired-arithmetic-diagnostic)
verified all 2,048 responses, four checkpoints, light monitoring, phase
deadlines and input hashes. A separate calculation using the two numbers
and operation in each rendered question reproduced the item and pair
totals. All 11 PowerWatch samples showed AC power and normal thermals.
Mean system CPU and GPU utilization were 30.26% and 72.36%.

No training, retries, extensions, confirmation inference or model adoption
occurred. This synthetic diagnostic covers a narrow range of integer
arithmetic. The two formats reuse the same facts. The absence of exact
prompt matches in the training corpus does not rule out prior exposure
to those facts.

## Next experiment

Test whether the models can recognize the correct number when they do
not have to generate it. For each question, score a fixed set of numeric
candidates including the correct result, an input number and plausible
wrong results. Match candidate lengths where possible and measure each
candidate's preference without the arithmetic question as a control.
Keep the paired endpoint. This would help decide whether to focus training
on arithmetic or on producing the answer in the requested format.
