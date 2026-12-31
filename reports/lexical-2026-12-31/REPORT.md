# Small text features helped some choices and hurt others

31 December 2026, 14:15:50–14:16:21 CET · [Protocol](CAPPED_PROTOCOL.md) ·
[Aggregate and source breakdown](aggregate.json)

**The primary combination missed its advancement rule.** It gained
nine answers on the 723 development items but lost seven on the subset
with at least four choices. Both paired intervals include zero. Leave
the SLM and its default policies unchanged. Do not advance this all-item
mix to a fresh panel.

| Policy | Hits /723 | Changed | Wins | Losses | Change in points (95% interval) | Hits /277 with ≥4 choices |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Shared SLM | 363 | 0 | – | – | – | 104 |
| Lexical only | 328 | 362 | 113 | 148 | −4.84 (−9.13 to −0.69) | 78 |
| SLM + half lexical | 372 | 168 | 62 | 53 | +1.24 (−1.52 to +4.01) | 97 |
| SLM + full lexical | 360 | 224 | 77 | 80 | −0.42 (−3.73 to +2.77) | 83 |

The main mix had 29 wins and 36 losses on the larger answer sets,
a change of −2.53 points (−8.30 to +2.89). Subtraction gives 275/446
versus 259/446 on smaller sets. That split suggests a direction to
investigate. Every source used a single choice count, so question
type and number of options remain confounded. These questions are
reused development data. The 298 other routes were excluded. The
10,000 within-source resamples describe sampling variability conditional
on the two fitted models. There is only one lexical training seed.

## Execution

The strict sampler retained 78,852 training examples from 27 sources
after all checks. The [historical sampler audit](RESERVOIR.md)
explains the earlier unstarted plan. Four shuffled passes presented
315,408 questions over 4,932 updates. The final model used 1,048,576
float64 coefficients (8 MiB), with 1,008,234 nonzero. Hash collisions
are possible. Mean training loss fell from 1.052 to 0.409. That training
signal did not establish generalization.

Feature construction took 15.43 seconds, fitting 6.64 seconds and
scoring the saved SLM logits with the new model 0.19 seconds. The
30.779-second supervised run included integrity and monitoring overhead.
The original neural inference cost is excluded. PowerWatch recorded
two samples on AC at normal thermals. The worker's four checks all
showed 25% charge. The 90% mean system GPU reading includes other
applications. The fit used NumPy on CPU. No SLM or Qwen weights changed.

## Verification

```sh
python3 -S -m tools.day_evidence capped
.venv/bin/python -m tools.day_evidence capped --replay
```

The public check reconciles source totals, bounds, control scores,
comparisons and the primary gate. Replay uses the original pinned inputs,
journal hashes, scoring rules and saved logits. It does not retrain the
classifier or regenerate neural answers.
