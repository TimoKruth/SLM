# Learning answers from distinct clues · 1 January 2027

Does practicing different questions with the same answer improve closed-book
recall on another naturally written question? Does choosing complementary
clues or reweighting answer tokens help? This is a development study on the
September causal decoder (97,536,768 parameters, checkpoint 0215720,
394,558,006 tokens). Start from 8dde293 plus the committed implementation
frozen in the run plan. Never update the parent or choose a checkpoint by score.

## Draw and safeguards

Use only Fresh47 rows originally from train. Freeze code and inputs before a
deterministic draw (seed 27010100). Block entire groups for spent internal
panels and pilot, three external panels (12-word overlap), prior factual
practice, confirmation and cross-split overlap. Include the older learning
inventory. Use open questions only, outside the failed option draw. Reject
conflicting or duplicate questions, answer copies, malformed targets and
overlong sequences. Use at most 64 tokens per training record including
markers, at most eight answer tokens. No alias expansion or synthetic labels.

Shuffle within exact TriviaQA answer. Take four distinct questions from
different groups, requiring unique normalized answers across sets. Reserve
the fourth without using it to choose the partner. Take 128 sets, one per
answer. A held question can concern a different fact about the same entity.
The base could have seen all four in September. Never call this an unseen
benchmark. Separately reserve up to 128 eligible unused development groups
each from TriviaQA and passage-based SciQ, one per group and unique passage,
with answers outside practice, at most 256 prompt tokens and eight answer
tokens. Require at least 32 per source. Never optimize on development.

## Four paired fits per seed

Use seeds 27010101–03. Randomly permute the same 128 answer slots each pass,
batch eight, 32 passes, 512 updates per fit. Always use the anchor on odd
passes. On even passes use the anchor again (repeat), a random second
question (vary), or whichever of the two remaining training candidates adds
more distinct nontrivial words beyond the anchor (curate, ties favor random).
This selection proxy can favor longer questions. Answer exposures and batch
order match, prompt token counts can differ. The fourth arm (balance) takes
identical curated batches and gives each example equal weight, doubling the
first answer token and EOS before within-example normalization. The other
three use mean cross-entropy over all answer tokens including EOS. Never
supervise the question, padding or trailing newline.

Each fit starts from the same frozen parent with new rank-16 residuals on
the upper six blocks, AdamW (0.9, 0.95), weight decay 0.01, norm clip 1,
32-step warmup to 0.0003 then cosine to 10%. Cache the frozen prefix only.
Save and reload each final adapter. Compare to the unmodified parent once.
Use the monitored launcher with a single 30-minute cap including checks,
inference and rests. Stop on STOP, lost power, unsafe battery or telemetry,
competing workload, numerical or integrity failure or deadline. No retries,
extensions or partial grading.

## Decision

Seal all 13 greedy journals before scoring. Stop at special tokens or 16
tokens. A limit hit always fails. Use exact canonical answers ignoring case
and whitespace. Report anchor, reserved same-answer question (primary), both
development sources, length stops and output collisions with practiced answers
on development. Report paired per-seed changes and percentile 95% intervals
from 10,000 paired answer-level resamples of seed-mean hit differences (seed
27010104). Same questions across seeds count once. Intervals condition on
three fits and one draw. No multiple-testing claim.

Primary contrast is balance versus repeat. Advance the package to independent
replication only for a strictly positive lower bound, a gain on every seed,
at most two fewer mean anchor hits, no more than two fewer mean hits per
development source versus parent, and no more than two extra mean length
stops across all probes versus repeat. Adjacent steps are exploratory.
No default switch, confirmation evaluation or general capability claim.
Retire every drawn group and prompt including unused partner candidates.
