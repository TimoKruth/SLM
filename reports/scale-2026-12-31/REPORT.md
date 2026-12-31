# Scaling made question selection more reliable

31 December 2026, 16:36:04–16:57:53 CET · [Protocol](PROTOCOL.md) ·
[Aggregate with gates, counts and timings](aggregate.json)

**Scaling passed the predeclared development rule.** Six of six seeds
routed both markers correctly on both halves after dividing the learned
logits by √768. Only one of six did so without scaling. Five seeds
improved and none regressed on that binary criterion, for an exact
two-sided sign probability of 0.0625. This is enough to justify a
follow-up. The six seeds share the same 192 practiced questions from
the [earlier study](../author-pairs-2026-12-31/REPORT.md).

## Changed wording with a new partner

Each row combines the two halves for one seed. Entries give ordinary
then scaled outcomes. Each pair requires the correct author for both
markers in both display orders. Intervals use 10,000 paired resamples
of pairs within half, conditional on the trained weights.

| Seed | Stable routing | Correct / 384 | Other author / 384 | All four correct / 96 | Pair difference in points [95% interval] |
|---|---|---|---|---|---|
| 311231 | No → Yes | 43 → 115 | 43 → 15 | 0 → 3 | +3.13 [0.00, 7.29] |
| 311232 | No → Yes | 91 → 129 | 31 → 15 | 1 → 4 | +3.13 [0.00, 7.29] |
| 311233 | No → Yes | 58 → 121 | 37 → 16 | 1 → 5 | +4.17 [1.04, 8.33] |
| 311234 | No → Yes | 98 → 121 | 25 → 13 | 4 → 4 | 0.00 [−4.17, 4.17] |
| 311235 | No → Yes | 94 → 123 | 26 → 18 | 4 → 3 | −1.04 [−4.17, 2.08] |
| 311236 | Yes → Yes | 149 → 137 | 12 → 16 | 5 → 4 | −1.04 [−3.13, 0.00] |

The median change was +1.5 fully solved pairs. Wrong-author
substitutions fell from 174 to 93 across repeated evaluations.
The last two seeds lost a fully solved pair each. Routing measures
whether at least 90% of the weight reaches the requested question
for each marker. Even perfect routing by this criterion left most
answers wrong. All omitted conditions scored zero. Keep the existing
default. Nothing here establishes a gain on unfamiliar facts.

## Other taught conditions

Each cell gives correct responses, fully solved pairs and other-author
errors. Denominators remain 384, 96 and 384. Across all six seeds,
two halves and all conditions including omitted items, 22 ordinary
and 12 scaled generations reached the 16-token limit.

| Seed | Ordinary practiced | Scaled practiced | Ordinary new partner | Scaled new partner |
|---|---|---|---|---|
| 311231 | 96 / 0 / 99 | 206 / 24 / 23 | 59 / 0 / 58 | 175 / 13 / 10 |
| 311232 | 158 / 11 / 68 | 213 / 22 / 27 | 108 / 6 / 32 | 176 / 13 / 13 |
| 311233 | 125 / 4 / 87 | 220 / 26 / 32 | 82 / 3 / 36 | 181 / 13 / 9 |
| 311234 | 173 / 16 / 57 | 222 / 29 / 19 | 131 / 9 / 31 | 185 / 15 / 9 |
| 311235 | 163 / 12 / 63 | 215 / 24 / 24 | 125 / 7 / 42 | 178 / 12 / 17 |
| 311236 | 238 / 30 / 14 | 223 / 27 / 27 | 206 / 19 / 12 | 188 / 12 / 14 |

## Decoder check and cost

All 2,304 checked continuations matched the independent decoder
token for token, including lengths. These checks cover 12 of the 144
batches, each with eight requests and 24 reloaded heads. Independent
decoding took 129.81 seconds and sharing the frozen prompt cache took
78.89 seconds, a 1.65× ratio of total times. All 12 comparisons favored
sharing. When independent decoding ran first, totals were 64.42
versus 40.02 seconds. In the other order they were 65.38 versus 38.87.
These times include prompt processing and exclude text tokenization
and journal writes. They measure repeated multi-head CPU work under
concurrent system load. They cannot predict single-request chat latency.

The 24 fits of 714,240 parameters used 9,216 updates, with the same
182,208 and 179,840 tokens per half A and B fit as before. Setup took
45.11 seconds, training 142.05 seconds and decoding with checks
1,102.60 seconds for 27,648 scored answers. Elapsed time was
1,308.55 seconds. Peak MLX memory measured during the fits reached
499.24 MiB. All 87 PowerWatch samples showed AC and normal thermal
state, with system CPU and GPU load averaging 27.39% and 87.57%.
Charge increased from 76% to 82% without pacing.

```sh
python3 -S -m tools.day_evidence scale
.venv/bin/python -m tools.day_evidence scale --replay
```
