# Spacing improved recall on practiced questions

30 December 2026 · [Protocol](PROTOCOL.md) · [Audit](aggregate.json) ·
[Exploratory counts](diagnostic.json) ·
[Reproduce](../../OPERATIONS.md#verify-factual-acquisition-and-controlled-sampling)

Spreading the same batches further apart gave **3 to 8 additional correct
answers out of 192** when both the question and instruction changed.
All four comparisons favored spacing. Only the first seed's intervals
excluded zero. Adding a second training wording had no consistent benefit.

**No measured gain on separate questions.** The parent and every adapter
scored **0/30** on the ordinary factual development subset. The parent's
30 answers reproduced the previous control. With the other 991 answers
held fixed, each route still scores 434/1,021. There was no new full-suite
run. The September default stays in place. No confirmation or Qwen run
was made, so this study cannot establish a smaller gap to Qwen.

## Taught versus omitted

Each row counts correct answers out of 192. The final column is the
paired gain in percentage points over the opposite half's adapter on
the same questions under both changes, with a 95% interval. All omitted
scores were zero across all four forms. Thus each correct answer under
both changes is a win and there are no losses against omission.

| Training | Seed | Original | Instruction | Wording | Both | All four | Gain vs omitted, pp |
|---|---:|---:|---:|---:|---:|---:|---|
| Parent | — | 1 | 1 | 1 | 1 | 0 | — |
| Plain, spaced | 1 | 30 | 23 | 19 | 15 | 13 | +7.81 [4.17, 11.46] |
| Plain, spaced | 2 | 29 | 25 | 22 | 17 | 17 | +8.85 [5.21, 13.02] |
| Plain, clustered | 1 | 15 | 16 | 11 | 9 | 8 | +4.69 [2.08, 7.81] |
| Plain, clustered | 2 | 19 | 15 | 14 | 14 | 11 | +7.29 [4.17, 10.94] |
| Rewrite, spaced | 1 | 21 | 21 | 19 | 16 | 14 | +8.33 [4.69, 12.50] |
| Rewrite, spaced | 2 | 24 | 19 | 21 | 17 | 14 | +8.85 [5.21, 13.02] |
| Rewrite, clustered | 1 | 16 | 13 | 12 | 8 | 8 | +4.17 [1.56, 7.29] |
| Rewrite, clustered | 2 | 16 | 13 | 13 | 12 | 8 | +6.25 [3.13, 9.90] |

## Paired comparisons under both changes

Wins and losses count questions that changed correctness, favoring the
first condition named in each comparison. Intervals are in percentage points.

| Comparison | Seed | Wins | Losses | Difference, pp | 95% interval |
|---|---:|---:|---:|---:|---|
| Spaced vs clustered, plain | 1 | 6 | 0 | +3.13 | [1.04, 5.73] |
| Spaced vs clustered, plain | 2 | 4 | 1 | +1.56 | [−0.52, 4.17] |
| Spaced vs clustered, rewrite | 1 | 8 | 0 | +4.17 | [1.56, 7.29] |
| Spaced vs clustered, rewrite | 2 | 7 | 2 | +2.60 | [0.00, 5.73] |
| Rewrite vs plain, spaced | 1 | 2 | 1 | +0.52 | [−1.04, 2.60] |
| Rewrite vs plain, spaced | 2 | 3 | 3 | 0.00 | [−2.60, 2.60] |
| Rewrite vs plain, clustered | 1 | 1 | 2 | −0.52 | [−2.60, 1.04] |
| Rewrite vs plain, clustered | 2 | 1 | 3 | −1.04 | [−3.13, 1.04] |

## What the errors reveal

These checks were added after seeing results. They do not change the
primary comparison. Each cell gives seed 1 / seed 2 under both changes.

| Training | Correct on taught | Expected if shuffled | Wrong taught responses using another target | Omitted responses using a taught target |
|---|---:|---:|---:|---:|
| Plain, spaced | 15 / 17 | 3.96 / 4.29 | 90 / 104 | 113 / 126 |
| Plain, clustered | 9 / 14 | 3.29 / 3.71 | 78 / 87 | 110 / 113 |
| Rewrite, spaced | 16 / 17 | 3.83 / 4.38 | 94 / 108 | 111 / 128 |
| Rewrite, clustered | 8 / 12 | 2.98 / 3.77 | 62 / 96 | 77 / 121 |

For a descriptive check, hold predictions fixed and uniformly permute the
unique taught answers within half and question type. A completed prediction
that matches a target of that type contributes 1 divided by the number of
targets of that type to expected correct. All other predictions contribute
zero. Actual scores exceed these expectations. This suggests some association
between questions and answers. It is a weak test because the shuffle also
breaks cues such as subject matter within each category.

The model often repeated a familiar answer on the wrong question. For
example, plain spacing on seed 2 gave 17 correct, but **104 of the 175
misses** matched another taught answer. All 15 plain spaced successes on seed 1
were also correct on seed 2, including eight of the 32 country questions. No fit answered a composer question correctly
under both changes. See the audit for every category and the exploratory
counts for each half.

Omission means that a fact's answer was never a target for that adapter.
Six answers also appeared as whitespace-delimited text in the opposite
half's inputs after case folding and whitespace normalization. Removing
all six left every joint success count unchanged out of 186. This check
cannot rule out aliases, prior exposure or semantic overlap.

## What changed

The [protocol](PROTOCOL.md) was fixed before inference. We selected 192
original-training TriviaQA questions with distinct reference answers.
The two halves each contain 24 author, 24 director, 24 year, 16 country
and eight composer questions. The shared 97.54M parent may have seen
these facts before. Each of 16 fresh adapters trained 712,704 parameters
on just one half. Each question therefore has a matched control from the
adapter trained on the opposite half. The two halves together measure
192 questions per condition and seed. They do not form one model.

Each fit used 384 updates of eight examples, with 32 presentations per
fact. Every 96-update window contained the same intact batches for both
orders, including row order within batches, token IDs, target masks and
multiplicities. Spacing changed the median gap between presentations
from three to twelve updates. It also changed which examples came last
and which learning rates they received. This estimates the effect of the
whole ordering policy.

All conditions used the same four instruction headers equally. Plain
kept the question text fixed. Rewrite substituted a second formulation
on half of the presentations. Only the wording comparison changes input
tokens. Both supervise the same answers. All fits used the same frozen
prefix cache implementation and reloaded the final adapter for scoring.

## How to read the scores

Each checkpoint answered four versions of each question. Original uses
the training form. Instruction changes only the header, wording changes
only the question, and both changes them together. All four counts a
question once if every form was correct. All 576 changed token prefixes
were distinct and absent from the 1,536 training prefixes across both
halves and wordings. These are template changes to familiar facts. They
were not individually reviewed for semantic equivalence.

The primary measure is normalized exact match under both changes. A
16-token cutoff counts as a miss. A single reference can reject valid
aliases. Intervals use 10,000 paired resamples within question type.
They describe item uncertainty conditional on this split, seed and
template set. Both seeds use the same questions. The comparisons are
reported separately without a multiple-comparison adjustment.

## Execution and decision

The one-shot campaign ran from 21:50:26 to 22:01:26 CET, using 659.934
of 1,200 seconds. Its 6,144 updates processed 49,152 examples including
repetitions, 1,618,368 nonpadding next-token positions and 256,512
supervised targets. Training took 376.76 seconds including 34.01 seconds
of cache construction. The highest training allocation reported by MLX
was 1,222.36 MiB. Available system memory at admission was 29.76 GiB.
All 44 PowerWatch samples showed mains power and normal thermals. Mean
GPU utilization was 99.32%, with a maximum sample gap of 15.05 seconds.

The parent and 16 endpoints produced 13,056 probe and 510 development
answers. Eight probes hit the length limit. No development response hit
its 256-token limit. The private audit checked all 234 frozen inputs,
reconstructed the cohort, verified all updates and endpoint hashes,
and rescored saved responses without further inference.

Use plain spaced practice as a control for the next experiment. A useful
next test would keep answer exposure fixed while grouping easily confused
facts for comparison. Measure how often answers are assigned to the wrong
question and test transfer on a separate, preselected sample. Improvement
on practiced facts alone is insufficient to change the default.
