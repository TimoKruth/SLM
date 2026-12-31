# The slot selector learned the instruction on only one seed

31 December 2026, 16:13:47–16:25:03 CET · [Protocol](PROTOCOL.md) ·
[Aggregate and weights assigned to each slot](aggregate.json)

**The effect did not replicate.** On new pairings with changed wording,
the learned selector got all four answers right on seven of 96 pairs
on seed one. On seed two it solved none. Both uniform controls solved
none. The selector failed the two-seed rule. Keep the existing default.

The two learned fits on seed one put over 99.9999% of weight on the
requested question for both visible markers. Both on seed two put over
99.9999% on the **first** question regardless of the marker. The
uniform controls used equal weights. These weights describe the extra
path. The frozen causal model always received both questions.

## Taught questions

Each cell gives correct responses out of 384, fully correct pairs
out of 96, and wrong responses naming the other author. The four
responses for a pair differ by slot request and display order. A pair
is correct only if both requested authors are generated correctly
in both orders. The 96 pairs combine two complementary fits, 48 pairs
from each. Every fact was an original TriviaQA training item.

| Policy | Seed | Practiced pair | New partner | New partner and wording |
|---|---:|---:|---:|---:|
| Uniform | 1 | 98 / 0 / 99 | 47 / 0 / 48 | 33 / 0 / 38 |
| Learned | 1 | 228 / 29 / 14 | 202 / 18 / 12 | 144 / 7 / 13 |
| Uniform | 2 | 105 / 0 / 102 | 53 / 0 / 55 | 43 / 0 / 43 |
| Learned | 2 | 99 / 0 / 97 | 50 / 0 / 51 | 38 / 0 / 36 |

On the primary contrast, seed one gained seven pairs and lost none,
+7.29 percentage points [2.08, 12.50]. Seed two had no wins or losses,
0.00 points [0.00, 0.00]. The latter interval is degenerate. The
10,000 paired resamples within half hold the fitted models fixed and
cannot address variation across training seeds. Do not pool the seeds.

All omitted conditions scored 0/384. Six outputs hit the 16-token
limit, all on the learned seed-one fits. Three were taught practiced
pairs, two were taught new pairings with original wording, and one
was an omitted new pairing. No primary response hit the limit.
The task tests new compositions of memorized answers in a structured
two-field format. It cannot establish general factual knowledge or
general instruction following. The shared parent may have seen the
selected training facts previously.

## Cost and checks

The [capacity check](CAPACITY.md) preceded selection. Each half used
384 rendered training examples and 384 steps per fit. Half A processed
182,208 tokens with 19,328 targets per fit. Half B processed 179,840
with 19,264 targets. Uniform added 712,704 trainable values and learned
added 714,240. Across eight fits there were 3,072 updates and 9,216
greedy answers. Cache setup took 45.71 seconds, fitting took 49.89
seconds, and the complete CPU run took 675.60 seconds. Peak MLX memory
during a fit reached 436.58 MiB. All 45 PowerWatch samples showed
normal thermals and AC. Charge rose from 68% to 72% without pacing.
Mean CPU and GPU load was 29.26% and 88.07% for the whole machine.

```sh
python3 -S -m tools.day_evidence authors
.venv/bin/python -m tools.day_evidence authors --replay
```
