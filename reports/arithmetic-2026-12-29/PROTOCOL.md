# Does changing one quantity change the answer correctly?

The [wording study](../wording-2026-12-29/REPORT.md) found one additional
joint success with a frequently repeated answer. This follow-up holds the
wording fixed within each pair. A constant guess cannot earn pair credit.

## Design

Generate 32 distinct pairs for each of addition, subtraction, multiplication
and exact division. Change the first operand in 16 pairs and the second in
16. Within each group, the correct answer increases eight times and
decreases eight times. The edited operand keeps its decimal digit count.
Exclude zero, one, negative or fractional answers and answers equal to either
operand. Check every answer using its inverse operation. No ordered fact
repeats within an operation, including reversed duplicates for commutative
operations.

Present the same 128 arithmetic pairs as short equations and as bead
stories, for 256 displayed pairs and 512 questions per model. The two
formats are correlated. Shuffle the individual questions once with a fixed
seed. Use the same order, fresh caches and the familiar request for the
final number. Generate the suite without drawing from the corpus. Check
for exact matches of prompts and question bodies against the training
questions and their blank-line-delimited paragraphs. Arithmetic facts may
have occurred elsewhere in training. This does not test unseen concepts.

## Scoring and controls

The primary result is the number of displayed pairs with **both answers
correct**, out of 256. Also count underlying pairs solved in both formats
(all four answers correct), out of 128. Report item accuracy, changed and
unchanged numeric predictions, direction of change, short misses, cutoffs
and per-operation counts. Measure paired wins and losses for E against
each comparator. Changing an answer in the right direction is insufficient
for pair credit.

Use the frozen runner's external grading mode to preserve the exact short
prompts and keep answers out of the model input. The [paired grader](../../arithmetic/suite.py)
regenerates the keys independently of model output. Use the existing
whole-answer or single final-line extractor and exact decimal comparison.
Reject ambiguous, missing and truncated results, even a correct-looking
prefix. Report every item in the denominator. The generic runner reports
external grades as unscored. Only the paired audit supplies arithmetic scores.

Compare with a constant that always emits the most frequent result in the
suite, selected with access to the keys to favor the control. Resolve ties
by choosing the smallest number. An exact arithmetic oracle checks the
upper bound. Neither control requires inference. A few pair successes
alone cannot establish general reasoning or rule out memorized facts.

## One-shot evaluation

Evaluate the September default followed by the December A (ordinary
continuation), B (fixed short instruction) and E (varied short instructions)
checkpoints. A, B and E received 1,000 updates from the same September
parent. Only B and E are matched for brief answer targets. There is no
training, confirmation evaluation, retry, extension or model promotion.

The [campaign](../../arithmetic/campaign.py) binds the generator, protocol,
suite, checkpoints and four version 2 plans. Use one combined 600-second
budget including input verification and all four monitored phases.
Pass only the remaining time to each phase with a three-second reserve.
Use greedy decoding, 1,024 context, 32 output tokens for a single number
and a 15-second task limit. The limit differs from earlier studies.
Stop on mains loss, stale PowerWatch, a STOP file or any failed phase.
The shared GPU lease covers the entire attempt. The read-only audit is
separate. Keep prompts, weights, response journals and machine logs local.
