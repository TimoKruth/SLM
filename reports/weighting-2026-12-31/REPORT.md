# More practiced facts survived a change of wording and partner

31 December 2026, 17:08:09–17:52:23 CET · [Protocol](PROTOCOL.md) ·
[Aggregate with per-fit measurements](aggregate.json)

**The combined method solved 16–21 of 96 pairs across six seeds,
up from 2–6 for the scaled base.** It gained a median of 15 pairs
and improved on every seed. The two-sided sign probability was
0.03125. The method passed the rule for replication. Both methods
routed both markers reliably on all seeds. The difference concerns
what happens after selecting the question.

## Changed wording with a new partner

Each entry gives correct answers out of 384, fully solved pairs
out of 96 and other-author substitutions out of 384. Each pair
requires correct answers for both requests in both display orders.
Rare weights words by training-question frequency. Double increases
the question contribution to the readout. Both applies both changes.

| Seed | Scaled base | Rare | Double | Both |
|---|---|---|---|---|
| 311251 | 110 / 2 / 15 | 186 / 16 / 10 | 121 / 6 / 4 | 176 / 18 / 1 |
| 311252 | 130 / 6 / 14 | 191 / 15 / 10 | 129 / 6 / 4 | 179 / 19 / 3 |
| 311253 | 128 / 3 / 12 | 171 / 8 / 12 | 129 / 7 / 1 | 174 / 16 / 3 |
| 311254 | 118 / 4 / 8 | 188 / 14 / 12 | 144 / 12 / 5 | 176 / 20 / 2 |
| 311255 | 144 / 5 / 17 | 189 / 16 / 13 | 136 / 8 / 4 | 188 / 19 / 1 |
| 311256 | 128 / 5 / 17 | 183 / 15 / 12 | 123 / 8 / 3 | 183 / 21 / 2 |

| Seed | Pairs gained | Pairs lost | Both vs base, percentage points [95% interval] |
|---|---:|---:|---|
| 311251 | 17 | 1 | +16.67 [9.38, 25.00] |
| 311252 | 18 | 5 | +13.54 [4.17, 22.92] |
| 311253 | 15 | 2 | +13.54 [6.25, 21.88] |
| 311254 | 17 | 1 | +16.67 [9.38, 25.00] |
| 311255 | 18 | 4 | +14.58 [6.25, 23.96] |
| 311256 | 19 | 3 | +16.67 [8.33, 26.04] |

The intervals use 10,000 paired resamples within half for fixed
weights. All six seeds used the same spent 192 questions. Counts
combine the two complementary fits per seed according to which
facts they were taught. All four policies passed the marker criterion
on every seed. The combined method made 12 other-author substitutions
versus 83 at baseline across repeated primary evaluations. Rare alone
often gave more individually correct answers than the combination.
The aggregate includes secondary paired contrasts.

## Costs and failure modes

With the original wording, fully solved practiced pairs ranged from
21 to 25 at baseline and 21 to 29 with both changes. On a new partner
without rewording, the corresponding ranges were 9–15 and 20–30.
The fact that a question retains its distinctive words after a rewrite
can favor this method. The results only establish improved use of some
practiced facts in a structured prompt.

**All omitted conditions scored zero.** Across repeated evaluations,
16-token cutoffs were 28 for base, 22 for rare, 62 for double and 140
for both. Of the 140, 111 came from the omitted halves. On the primary
taught condition the combined method had 13 cutoffs versus seven at
baseline. Length stops count as errors. Keep the existing default.

## Execution

The 48 fits used 18,432 updates and produced 55,296 scored answers.
Each fit had 714,240 trainable values, with 182,208 input and target
tokens in half A and 179,840 in half B including 19,328 and 19,264
targets respectively. Setup took 45.15 seconds, training 274.08
and decoding with checks 2,315.71. The full run took 2,654.36 seconds.
All 4,608 checked sequences matched the direct decoder. The matched
batches took 173.40 seconds with shared prompts and 275.70 with
separate decoding. This measures multiple heads on the same CPU.
Peak MLX memory during fits was 571.52 MiB.

All 177 PowerWatch samples showed AC and normal thermals. System CPU
and GPU utilization averaged 26.88% and 86.88%. Charge increased from
86% to 98% without pacing. The [similar distractor protocol](../neighbors-2026-12-31/PROTOCOL.md)
was registered during the run, before scoring.

```sh
python3 -S -m tools.day_evidence weighting
.venv/bin/python -m tools.day_evidence weighting --replay
```
