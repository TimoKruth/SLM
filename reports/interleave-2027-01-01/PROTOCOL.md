# Does training on unrelated examples reduce misplaced answers?

1 January 2027. Independent follow-up to [natural clues](../clues-2027-01-01/REPORT.md).
The first trial showed many practiced answers on unrelated trivia. Test a
mixed objective against masking those extra labels. Do not select or grade
any previous panel. Use September checkpoint 0215720, unchanged, and the
committed code following 889f55e plus the plan hashes.

## One fresh draw

Use only original-train TriviaQA in Fresh47. Apply the natural-clue format,
length, copied-answer, deduplication and conflict rules, historical practice,
all spent question and passage sets including the January draw, external
12-word exclusions and split checks. Screen whole groups. Keep earlier
learning and January practice answers out of the training pool. Use no
choice tasks or confirmation examples. Draw seed 27010200. Select 96 distinct
answers with three questions each from different groups, two for training
and one reserved. Choose 3,072 additional questions with unique other answers.
Reserve 256 development questions with different groups and answers outside
both pools. No development training. Retire all drawn groups after this run.

## Intervention

Three paired seeds 27010201–03. In 32 shuffled passes, alternate first and
second questions by pass. Each eight-row batch has four repeated targets
and four unrelated questions, each unrelated question appearing once.
For control mask every unrelated target. For mixed train on both halves.
Use the same examples, order, initial adapter, and mean cross-entropy over
active answer tokens including EOS. Additional supervision is intentional.
The causal decoder has no cross-row attention or batch normalization.
Use the same frozen-prefix cache, rank 16 on six upper blocks, 768 updates,
32-step warmup, cosine decay from 0.0003 to 0.00003, AdamW (0.9, 0.95),
weight decay 0.01 and norm clipping at one.

Generate greedily once per final reloaded adapter and unmodified parent.
Seal all seven journals before scoring. Use 16 tokens, fail length stops,
case and whitespace normalized exact canonical answers. Report both practiced
questions, the reserved question, development, stops and collisions with
each answer pool. A collision counts a normalized output from either pool
on development, even for the masked control, including length stops.
Use word sequences after Unicode normalization, case folding and punctuation
removal for collisions.

## Decision and limits

Primary is mixed minus control collision rate on the unrelated development
questions. Use paired seed-mean differences by question, 10,000 bootstrap
draws with seed 27010104 and a percentile 95% interval. Advance only to
replication if its upper bound is negative, all three seeds reduce collisions,
mean hits drop by at most two on each of the three practice-related panels,
development mean hits are at least the parent's, and mean total length stops
rise by at most two versus control. No model adoption. The decoder may have
seen training questions in September. A reduction in collisions can coexist
with wrong answers. This estimates behavior on one source and one draw.

One 30-minute cap including power rests, verification and scoring. Light
monitoring, exclusive lease, AC, thermal and battery pacing required. Stop
on STOP, unsafe resources, nonfinite updates, failed integrity or deadline.
No retries, extensions, partial scoring or early checkpoint selection.
