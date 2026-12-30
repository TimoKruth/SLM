# Factual acquisition with identical batch exposure

Use the shared 97,539,072-parameter FP32 parent, a new rank-16 adapter
on the top six blocks per fit, and no earlier adapter weights. Route
only the factual development questions to each specialist. This is a
new supervised experiment, independent of the closed 21:00 campaign.
Hard cap 1,200 seconds including model checks, training and inference.
One attempt with light monitoring, mains, PowerWatch, memory and GPU
exclusion checks. No retries, extensions, confirmation, Qwen or adoption.

## Cohorts

Before inference select 192 original training records from TriviaQA.
Require unique groups, normalized prompts and answers. Exclude prior
factual probe sets, single-pass factual records, development and
confirmation groups and normalized prompts, retired request lists and
recognized external stem overlaps. Limit the packed sequence to 64
positions and the answer to eight tokenizer pieces. Do not select by
model output. The original shared model could already have seen these
facts. This studies additional acquisition on familiar sources.

Two disjoint halves contain 24 author, 24 director, 24 year, 16 country
and eight composer questions each. The initial CPU search for 48 unique
country answers yielded 46. The five-category allocation was chosen
before training. Each half is taught separately. Compare the same
question when taught and when omitted by the opposite adapter on the
same seed. A single random split cannot characterize split uncertainty.

## Paired design

For both halves and both seeds, cross two training factors.

- Original questions versus adding one fixed surface rewrite on half
  of the presentations. Both arms use the same four instruction headers
  equally. Supervise only the same answers including their end token.
- Spaced versus clustered practice. Divide 96 facts into four groups of
  24. Within each 96-update window, present each group under eight
  frames. Spaced cycles groups after three updates. Clustered finishes
  all 24 updates for one group before advancing. Rotate which group
  starts each window. Verify the complete ordered row IDs and frame
  multiset including multiplicity in every window before admission and
  from each training journal afterward. For a fixed wording condition,
  each ID and frame references the same packed tokens and labels. Do
  not redraw from a pool. Wordings intentionally differ across the
  augmentation contrast.

Each fit runs 384 updates of eight examples, 32 presentations per fact.
Use fresh AdamW, betas 0.9 and 0.95, bias correction, weight decay 0.01,
norm clip 1, 24-step warmup to 0.0003 then cosine decay to 10%. Use a
private FP32 activation cache for the immutable lower six layers within
each fit. The earlier cache comparison found small numerical differences
from direct training. All arms use the same implementation here. Reverse
the order of conditions on the second seed. Only final reloaded adapters
are eligible.

## Readout

Test the shared parent and every adapter under the original instruction
and question, a new instruction alone, a third question wording alone,
and both changes. Greedy generation, 16-token limit, exact normalized
answers, truncations counted as wrong. Use a single stored reference.
The third wording is held out from adapter training. The rewrites are
deterministic templates without individual semantic review.

Primary outcome is correct answers under both changes on the 192 taught
questions, combining the two complementary halves once per seed. Report
all four matched contrasts separately by seed, wins and losses and 95%
paired intervals from 10,000 resamples within question type. Compare
taught versus omitted on the same questions. Report original recall,
all-four consistency and 30 ordinary factual development questions
separately. For development keep the original 256-token limit and the
991 other answers fixed. Never add the two halves' development totals
or present a pair of specialists as a single network. The seeds share
examples. Intervals exclude seed and template variation. No claim of
external generalization from success on these probes.
