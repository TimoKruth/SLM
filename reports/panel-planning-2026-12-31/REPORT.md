# How likely is a paired test to detect a two-point gain?

31 December 2026 · Post-hoc planning calculation · No new model run

**With 923 independent groups, an assumed two-point gain and a 7%
rate of differing correctness, the chance of a significant positive
result is about 59%.** If that rate is 15%, the chance falls to 32%.
A decision about the next benchmark needs both a useful effect size
and an assumption about how often just one method is right.

The [support comparison](../support-2026-12-31/REPORT.md) recorded
34 wins and 29 losses against the shared model. On 63 of 923 questions
exactly one method was right, about 7%. A switch from one wrong
answer to another does not count. The 15% case is a sensitivity
scenario. Neither rate is guaranteed on a new sample. The assumed
gain of two percentage points is hypothetical. The observed five
extra hits and their original paired interval remain unchanged.

## Scenarios for a single future comparison

| Independent groups | Differing correctness | Chance of detecting a +2 point gain |
|---:|---:|---:|
| 923 | 7% | 59.35% |
| 923 | 15% | 31.82% |
| 2,000 | 7% | 91.50% |
| 2,000 | 15% | 61.66% |
| 4,000 | 15% | 89.84% |

These illustrate the cost of uncertainty. If a design needs 80%
power under both scenarios, 2,000 groups would be insufficient.
Check available group and source counts before reserving any new
questions. A larger panel of similar questions can still be biased.
Repeating a question with new seeds or two option orders does not
increase the independent group count.

## Assumptions and reproduction

Assume one binary result per method per group and independent,
identically distributed groups. Let q be the probability that exactly
one method is right, and g the expected accuracy difference. With
N groups, the number D with different correctness is binomial with
parameters N and q. Conditional on D, the number of losses is binomial
with parameters D and (q − g) / (2q). For each possible D the
[calculator](../../tools/paired_power.py) finds the largest loss count
whose null binomial lower tail at probability 0.5 is at most 0.025.
It sums the alternative probability through that count and averages
over D. This uses the positive rejection region of the two-sided exact
McNemar test at 5%. Thresholds use integer arithmetic and probabilities
use floating point.

```sh
python3 -S -m tools.paired_power --groups 923 --discordance-pct 7 --gain-pp 2
```

This illustration does not reproduce the earlier source-stratified
bootstrap or any multiple-comparison decision. Clustering, source quotas,
training variation and selection among candidates can change power.
For an actual study, choose the analysis, target effect and sample size
before the draw, accounting for its sampling design. No new sample is
allocated here. All existing panels remain retired.
