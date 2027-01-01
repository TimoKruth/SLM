# The 98M decoder learned to reuse answers, sometimes in the wrong place

**Keep the September model.** The full intervention gained 11, 7 and 5
correct responses on reserved questions versus repetition. Its mean paired
gain was 5.99 percentage points (95% interval +0.26 to +11.98).
It lost 8.33 correct answers on the practiced anchors, exceeding the
two-answer tolerance. It also lost both correct answers on unrelated trivia.

## Results

Each cell gives the three seed counts out of 128, in order. Parent ran once.
A collision means the answer on unrelated TriviaQA matched one of the
practiced answers after punctuation and case normalization. None of those
answers could be correct on this development panel.

| Recipe | Anchor | Reserved question | Other trivia | Trivia collisions | SciQ |
| --- | --- | --- | --- | --- | --- |
| September | 9 | 7 | 2 | 3 | 21 |
| Repeat | 116, 117, 115 | 24, 31, 28 | 0, 0, 0 | 51, 56, 51 | 21, 18, 22 |
| Two questions | 108, 108, 104 | 37, 39, 42 | 0, 0, 0 | 72, 68, 70 | 23, 19, 21 |
| Complementary clues | 108, 109, 108 | 35, 39, 41 | 0, 0, 0 | 69, 67, 72 | 20, 20, 22 |
| Balanced loss on complementary clues | 108, 108, 107 | 35, 38, 33 | 0, 0, 0 | 58, 58, 62 | 21, 20, 20 |

The simplest variation produced the largest exploratory gain over repetition
(+9.11 points, +3.13 to +15.10). Selecting complementary clues changed 51
of 128 partners and gave −0.78 points against random partners (−5.21 to
+3.65). Reweighting the first token and EOS gave −2.34 points against
the identical curated examples (−4.95 to 0). One parent response hit the
16-token limit. No adapter did. Generation was greedy and canonical exact
match ignored case and whitespace. The same 128 answers were resampled
as units across seeds. Adjacent comparisons were exploratory.

## Scope and audit

Of 72,966 candidates, 44,115 passed. Exclusions in first-match order included
14,754 prior or blocked records, 147 conflicts or duplicates, 133 answer
copies and 13,817 format, target or length failures. All four questions came
from the original training pool. The fourth was reserved from these fits
only. A shared answer may link distinct facts. The parent may have seen the
questions in September. Neither general knowledge gains nor an external
benchmark improvement follow from this result.

From 18:37:28 to 18:42:34 CET on 1 January 2027, 12 separate rank-16
adapters completed 6,144 updates and 13 endpoints generated 6,656 responses.
Each fit supervised 19,008 tokens across 4,096 examples. Nonpadding shifted
token totals were 169,632 for repeat, 168,496 for varied and 173,456 for
each curated fit. The 306-second run included 18 pacing decisions. All 20
PowerWatch samples were on mains with normal thermals. Mean system GPU
load was 89.15%, reported battery minimum 100%. The peak MLX allocation
was about 1,668 MiB. No retries, deviations or early checkpoint selection.

[Protocol](PROTOCOL.md) · [Frozen draw](preparation.json) · [Per-fit evidence](aggregate.json)

Run `python3 -S -m tools.clues_evidence` to check the public totals and
decision. On the research Mac, `.venv/bin/python -m tools.clues_report`
also verifies frozen inputs, adapters, step logs, retirement, sealed responses
and paired intervals without running inference. All 768 drawn groups are
retired. A fresh study can test mixing unrelated questions into training to
reduce collisions while preserving recall.
