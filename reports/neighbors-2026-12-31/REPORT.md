# More fully solved pairs with similar distractors, but more length stops

31 December 2026, 17:54:41–18:17:47 CET · [Protocol](PROTOCOL.md) ·
[Aggregate with per-fit results](aggregate.json)

**The combined method gained 11 fully solved pairs out of 96 at the
median.** It improved this endpoint on all six seeds, passing the
predeclared rule on different practice material. The two-sided sign
probability was 0.03125. The method had substantially more length
stops and lost accuracy on practiced pairings. Keep the existing
default.

## Similar partner, with a neutral wrapper

Each row combines the two complementary fits per seed. The two numbers in
each metric are for the scaled base and then the combined method. Both
methods use a learned slot projection. The combined method gives
distinctive question tokens more weight and doubles the influence of
the question signal. A pair requires both answers for both display
orders. The denominator for individual responses is 384.

| Seed | Correct | Other answer | Fully solved / 96 | Pair wins / losses | Pair gain, percentage points [95% interval] |
|---|---|---|---|---|---|
| 311261 | 164 → 172 | 94 → 50 | 4 → 16 | 14 / 2 | +12.50 [5.21, 20.83] |
| 311262 | 167 → 184 | 92 → 46 | 7 → 17 | 13 / 3 | +10.42 [3.13, 18.75] |
| 311263 | 167 → 169 | 93 → 46 | 5 → 15 | 13 / 3 | +10.42 [3.13, 18.75] |
| 311264 | 173 → 176 | 82 → 51 | 10 → 14 | 9 / 5 | +4.17 [−3.13, 11.46] |
| 311265 | 166 → 189 | 93 → 48 | 4 → 19 | 18 / 3 | +15.63 [7.29, 23.96] |
| 311266 | 163 → 188 | 91 → 52 | 5 → 18 | 13 / 0 | +13.54 [7.29, 20.83] |

Other-answer substitutions fell from 545 to 293 across repeated
primary evaluations. All six seeds met the stable routing criterion
on both arms. One of the six paired intervals included zero. These
intervals use 10,000 resamples within half for fixed weights. All seeds
shared the same questions. The added prefix preserved the original
question verbatim, so this is not a semantic paraphrase test.

## Tradeoffs

| Condition | Base correct / 384 | Combined correct / 384 | Base fully solved / 96 | Combined fully solved / 96 |
|---|---:|---:|---:|---:|
| Practiced pairing | 307–319 | 249–268 | 53–59 | 34–43 |
| Similar partner | 200–225 | 197–221 | 11–18 | 19–28 |
| Similar partner plus wrapper | 163–173 | 169–189 | 4–10 | 14–19 |

Every omitted condition scored zero. The 16-token limit counted as a
miss. Across 13,824 responses per method there were **148 versus 837**
cutoffs. For the three taught forms in table order the counts were
13, 14 and 17 versus 49, 36 and 63. For omitted forms they were
21, 43 and 40 versus 166, 186 and 337. The larger effect on omitted
items makes output length a separate reliability concern. The
[position study](../position-2026-12-31/PROTOCOL.md) was registered
before scoring.

## Selection and resources

The original training filter left 39,273 questions and 14,548 eligible
edges. The 96 similar pairs had word-set Jaccard similarity between
0.40 and 0.83, median 0.50. Only the two less similar training
partners were used during fitting. Lexical similarity can reflect a
template shared across unrelated subjects. The parent may have seen
these training questions before. The test addresses new combinations
of practiced information. It cannot establish recall of untaught
facts or close the measured Qwen gap.

The 24 fits of 714,240 trainable values each used 9,216 updates.
Half A processed 176,768 tokens including 13,760 targets per fit and
half B processed 175,616 including 15,104 targets. Setup took 46.27
seconds, fitting 137.14 and decoding with checks 1,183.05. Elapsed
time was 1,385.97 seconds. All 2,304 token-sequence comparisons
matched among 27,648 scored answers. Matched shared and independent
decoding times were 92.17 and 144.61 seconds. Peak MLX memory during
fits was 506.13 MiB. All 93 PowerWatch samples showed AC and normal
thermals, with mean system CPU and GPU load 26.65% and 87.56%.
Charge rose from 98% to 100% without pacing.

```sh
python3 -S -m tools.day_evidence neighbors
.venv/bin/python -m tools.day_evidence neighbors --replay
```
