# Token alignment did not improve shared choices

31 December 2026, 17:00:49–17:02:20 CET · [Protocol](PROTOCOL.md) ·
[Aggregate with per-source counts](aggregate.json)

**The attention mean scored 362/723 versus 363 for shared.** It
gained three on the 446 smaller choice sets and lost four on the
277 larger ones. It gained six and lost four versus uniform pooling,
+0.28 percentage points [−0.55, +1.11]. Neither attention seed beat
the shared control. The comparison failed the advancement rule.

| Policy | Total / 723 | Small / 446 | Larger / 277 | Changed | Wins | Losses | Difference vs shared, points [95% interval] |
|---|---:|---:|---:|---:|---:|---:|---|
| Shared | 363 | 259 | 104 | — | — | — | — |
| Uniform 311241 | 365 | 262 | 103 | 65 | 23 | 21 | +0.28 [−1.52, 2.08] |
| Uniform 311242 | 362 | 262 | 100 | 83 | 27 | 28 | −0.14 [−2.08, 1.80] |
| Uniform mean | 360 | 259 | 101 | 68 | 21 | 24 | −0.42 [−2.21, 1.38] |
| Attention 311241 | 360 | 261 | 99 | 66 | 20 | 23 | −0.42 [−2.21, 1.25] |
| Attention 311242 | 361 | 263 | 98 | 82 | 28 | 30 | −0.28 [−2.35, 1.66] |
| Attention mean | 362 | 262 | 100 | 65 | 22 | 23 | −0.14 [−1.94, 1.66] |

The means average logit corrections before choosing an answer. Changed
answers include switches between two wrong options. The intervals
condition on the fitted heads and use 10,000 paired resamples within
source. Each source contributed just one choice count. The repeated
development panel is unsuitable for independent confirmation. No
other routes or Qwen models participated. Keep the existing default.

## Data, constraints and cost

Both heads used the frozen 768-wide shared SLM embedding projected to
64 dimensions and the same cached two-order logits. Across 23,943
original training examples, the new head clipped 6,018 stems and 865
of 76,530 options. At evaluation it clipped 180 stems and 49 of 2,353
options. Both ends were kept. The shared control still had its full
original context. Removing the middle of a passage can remove critical
evidence. The head has no positional input within the retained text.

All four fits used 1,125 updates each, 5,193,939 nonpadding input tokens
and 71,829 targets per fit. Reversing the option slots changed no
correction after restoring display coordinates. The two attention fits
took 22.09 and 21.05 seconds and the two uniform fits 17.68 and 16.66
seconds. Total elapsed time with cached logits was 91.77 seconds,
excluding the cost of the earlier [encoding run](../context-choice-2026-12-31/REPORT.md).
Peak MLX memory during fitting was 62.51 MiB. All six PowerWatch
observations showed normal thermals and AC. Charge rose from 83% to
84%. Average system CPU and GPU utilization was 24.39% and 89.83%.

```sh
python3 -S -m tools.day_evidence interaction
.venv/bin/python -m tools.day_evidence interaction --replay
```
