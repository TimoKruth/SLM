# Varying math instructions · 29 December 2026

**Keep the September model.** Varying four short instructions during
training helped on one additional math problem across both new wordings.
Very short wrong answers nearly doubled. The variant failed the
[predeclared criteria](PROTOCOL.md) for replication.

## Same 128 problems under different instructions

Each cell counts correct answers. The last column requires a correct answer
under both new instructions on the same question. The two wordings are
paired observations. There are 32 problems each from AQuA, GSM8K, MATH and
TabMWP.

| Training | Original | Familiar short request | New 1 | New 2 | Both new |
| --- | ---: | ---: | ---: | ---: | ---: |
| A · standard continuation | 3 | 3 | 2 | 4 | 1 |
| B · fixed instruction | 3 | 8 | 5 | 4 | 3 |
| E · varied instructions | 3 | 7 | 6 | 6 | 4 |

Compared with B, E kept all three joint successes (one AQuA and two
TabMWP) and added one GSM8K problem. No MATH problem was correct under
both wordings. The one additional success is weak evidence for better
reasoning. On the first wording, E gave the same one-token answer on six
GSM8K problems and missed five. On the second it gave the winning response
on seven and missed six.

## What changed when generation stopped sooner?

Each row covers 256 responses, two for each problem. A repetitive cutoff
requires a six-word sequence repeated at least five times at the token
limit. A very short miss has at most two generated tokens.

| Training | Repetitive cutoffs | Very short misses | Repeated wrong answers |
| --- | ---: | ---: | ---: |
| A | 139 | 29 | 20 |
| B | 115 | 53 | 23 |
| E | 86 | 105 | 75 |

Of B's 115 repetitive cutoffs, E repeated to the limit on 78, gave a
very short wrong answer on 31, missed another five and solved one.
E also introduced eight repetitive cutoffs on other problems. Fewer
cutoffs came with 52 additional very short misses, which failed the
short-answer guardrail.

The repeated-answer count and the breakdown of individual transitions
are exploratory diagnostics added after the protocol. The count includes
each nonempty wrong answer whose exact trimmed text occurred on at least
two missed questions within one source and wording. It overlaps the other
columns. A repeated value can be valid on different questions.

## Retention on original development prompts

| Training | Correct / 1,064 | Non-math source mean | Math / 128 | Native math / 128 |
| --- | ---: | ---: | ---: | ---: |
| A | 315 | 34.15% | 3 | 5 |
| B | 326 | 35.24% | 3 | 4 |
| E | 329 | 35.52% | 3 | 4 |

Against B, E gained one answer each in ARC, Cosmos QA, QQP and SciQ,
and lost one in SciTail. All three models solved the same three TabMWP
problems under the shared grading rule. The original prompts can request
explanations, while that rule expects a bare or marked answer. Replaying
the native scorer separately also found no math gain over B.

The full development suite covers 46 sources and 13 families. HotpotQA has
no safe direct holdout. The 205 externally graded tasks are excluded from
accuracy. The non-math mean weights each of 34 scored sources equally.
This single-seed study reuses development questions and tests new wording.
It provides no independent confirmation of transfer to new problems.

## Verification and next experiment

The [preparation record](preparation.json) binds the control plan, the
protocol and the new batches. Across 16,471 record occurrences, E changed
990 instruction token positions from B. Each of the 1,000 updates matched
B's learning rate and cumulative token count. Both predicted 1,802,712
tokens. The new FP32 checkpoint and all 2,165 new answers passed the
[read-only audit](../../OPERATIONS.md#instruction-wording-study).
[Aggregate evidence](aggregate.json) includes the paired counts, training
and journal hashes and per-source results.

The run took 21 minutes 3 seconds of a 30-minute cap, from 20:11:05 to
20:32:08 CET. All four phases used light monitoring. Admission recorded
28.58 GiB available memory. All 84 PowerWatch samples showed AC power
and normal thermals. Mean system CPU and GPU utilization were 37.17%
and 79.68%. No retries, confirmation evaluation or model adoption occurred.

The next useful test is whether answers change correctly when the numbers
in a problem change. Start with a separate set of paired arithmetic
problems with independently computed answers. Keep wording fixed within
each pair, change one quantity so the correct result must change, and
require both results to be correct. Compare with a constant-answer control
before spending more time on training.
