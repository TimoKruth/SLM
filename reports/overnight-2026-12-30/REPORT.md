# What improved on 30 December

**The shared model picked and extracted answers better on additional groups.**
On 464 questions held back from this round of development, the routed SLM
answered 197 correctly. That is 45 more than the September model given its
stronger option-scoring method. Ordinary generation showed no clear improvement.
Both local Qwen references still answered substantially more questions.

## Locked comparison

| System | Correct / 464 | Accuracy | Length stops | Median answer time |
| --- | ---: | ---: | ---: | ---: |
| September, greedy | 128 | 27.6% | 27 | 17.8 ms |
| Shared, greedy | 125 | 26.9% | 24 | 18.1 ms |
| September, option likelihood | 152 | 32.8% | 18 | 16.3 ms |
| **Shared, routed** | **197** | **42.5%** | **15** | **10.2 ms** |
| Qwen 3.8 27B | 327 | 70.5% | 10 | 1,452.8 ms |
| Qwen 4 35B-A3B | 297 | 64.0% | 8 | 548.4 ms |

The primary comparison yielded **97 gains and 52 losses**, or +9.70
percentage points. The descriptive 95% paired bootstrap interval was
+4.74 to +14.44 points across 10,000 resamples within source. Comparing
the two greedy generators gave 31 gains and 34 losses, or −0.65 points
(interval −3.88 to +2.59). One training seed limits inference about
future runs. The intervals reflect sampling questions within this pool.

The routed model used the option head 332 times, a passage span 50 times
and the ordinary decoder 82 times. It gained most over the likelihood
baseline in reading and extraction (+12), science and causality (+10)
and commonsense and social tasks (+8). Factual knowledge remained 0/16
and mathematics 8/64. Family samples are small.

All six passes finished and passed their checks before scoring. Each item
came from a different group, excluding training, standard development,
paired passages, pilot and confirmation groups. The draw came from the
same underlying Fresh47 development pool. Familiar formats, facts and
historical exposure remain possible. Coverage is 30 scorable sources
across 11 families. This is an internal replication, with no external
benchmark or general parity claim. **Retire these questions from further
optimization.** The [protocol](REPLICATION.md) and [aggregate results](replication.json)
include the group rules, sample counts, scorer, model fingerprints and
all pairwise comparisons specified for the study.

Each system received the same task and a 256-token answer budget. Length
stops counted as misses. The SLM wrapper consumed the answer instruction,
while Ollama used each Qwen chat template with thinking disabled. Selection
and extraction can return an answer in a single forward pass. Reported
times measure different serving stacks and work per request on one Mac.
They exclude the cost of training and cannot determine raw decoder speed.
PowerWatch recorded mains power and normal temperature throughout the
sampled passes. The host showed some swap-out activity during Qwen 4.

## Development and training

- The first [reader attempt](INTERRUPTION.md) stopped after 8,525 of
  9,000 updates during a macOS process check. It supplied no evaluated
  checkpoint. The supervisor now checks the process list once more for
  that specific race and still stops on persistent errors. Subsequent
  long training runs saved rolling recovery snapshots.
- The [matched option study](ORDER-RESULTS.md) trained two models for
  12,000 updates each. Shuffling reduced answer changes when reversing
  the internal option order from 413 to 137 of 723. Accuracy changed little.
- The [shared model](JOINT.md) added 2,304 parameters to the September
  decoder. It trained for 27,000 updates on 34,852,940 nonpadding positions
  across three objectives. It reached 434/1,021 on nonpilot development
  and 145/448 on the separate extractive reading diagnostic.
  [Breakdown by route and source](DEVELOPMENT.md)

## Local deployment measurements

The [first batch test](speed.json) matched all 1,469 serial outputs,
including method, token count and length stops. Broad development took
33.23 seconds versus 54.09 seconds serially. The passage diagnostic took
9.13 seconds versus 7.20 seconds. Those runs occurred at different times.

The [weight conversion study](COMPACT.md) used the same two development
sets. Each row is a separate representation of the shared model. Times
include answering the entire indicated set in batches and exclude loading.

| Weights | File MB | Broad / 1,021 | Passage / 448 | Broad time | Passage time | Changed answers or stops / 1,469 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FP32 | 390.17 | 434 | 145 | 32.90 s | 9.71 s | 0 |
| FP16 matrices | 220.30 | 434 | 145 | 53.85 s | 7.88 s | 3 |
| 8-bit | 109.81 | 438 | 145 | 31.79 s | 7.06 s | 28 |
| 4-bit | 61.06 | 430 | 146 | 31.96 s | 6.70 s | 282 |

8-bit weights saved 71.9% of file bytes. All 448 passage outputs matched,
but 28 broad outputs changed, with four additional correct answers.
The 8-bit model was **absent from the locked comparison**. These single
timings do not establish an accuracy improvement or a reliable speed
advantage. The [full audit](compact.json) includes individual precision
hashes and paired score changes. The FP16 variant kept the embedding,
normalization and heads in FP32.

The September checkpoint remains the default. The shared model is
[available by explicit request](../../CHAT.md#experimental-shared-model).
All weights, seeds for held-out draws, individual responses and datasets
remain private. [Read-only verification](../../OPERATIONS.md#overnight-training-and-reference-checks)

## Short-answer follow-up

A [rank-16 adapter](FALLBACK.md) with 712,704 trainable parameters
completed 4,800 updates over 38,400 training draws. It changed only the
157 ordinary generation requests in the shared FP32 evaluation. Correct
answers rose from 21 to 27 on those items, or **434 to 440 of 1,021**
overall. The [audit](fallback.json) found six gains and no losses.
Generated tokens fell from 11,125 to 302 and length stops fell from 33
to zero. This uses a different policy from the locked comparison.

Gains came from GSM8K (+3), MATH (+1) and TabMWP (+2). As an exploratory
check, reassign each pair of saved answers to another random ordering
of questions within the same source. Over 10,000 such permutations of
the 93 math items, the mean gain was 1.31 and three draws gained at
least six. This suggests some question dependence, while the adapter still
repeated a single answer on 13 of 31 MATH items. The check was devised
after scoring. It cannot verify the reasoning process, rule out shortcuts,
or establish transfer. [Reassignment diagnostic](answer-alignment.json)

## Throughput on a queued workload

The [scheduling comparison](PACKED.md) ran each schedule twice in a
single process, reversing the order on the second pass. All **8,814**
results matched the saved serial answer, route, token count and length
stop. Each pass included tokenization and answer rendering.

| Schedule | Broad items/s | Passage items/s |
| --- | ---: | ---: |
| Consecutive groups of eight | 31.37 | 58.18 |
| Group by method and length within 128 requests | 30.65 | 88.44 |
| Group and release finished cache rows | **39.10** | 86.93 |

Grouping alone slightly slowed the broad workload. Releasing finished
cache rows as well raised throughput by 24.6% on the broad suite and 49.4%
on passages versus consecutive batches. Only grouping affects the all-span
passage path. The small timing difference between the two grouped passage
passes is expected measurement variation. A window of up to 128 inputs
can add queueing delay. Use it for offline batches. These results cover the
shared FP32 model without adapters. [Timing audit](packed.json)

## Consistency follow-up

The [option adapter](CONSISTENCY.md) completed 4,800 updates over 28,918
training draws with each shuffled option set paired with its reverse.
This **failed to improve either endpoint**. Option accuracy dropped
from 363 to 356 of 723 (18 gains and 25 losses), giving 427/1,021
overall. Reversal disagreements rose from 136 to 143. Entailment gained
four answers but displayed choices lost six and yes/no lost five.
[Aggregate evidence](consistency.json). The adapter remains a research
control. All follow-ups leave the September checkpoint unchanged.

## End-to-end adapter deployment

Four [combinations](COMPOSITION.md) answered all 1,469 development
questions after loading the saved weights. The two FP32 deployments
exactly matched the corresponding separate serial paths. The 8-bit
short-answer variant differed from FP32 short on 19 broad items, including
12 generated answers. No adapter changed a passage prediction.

| Deployment | Broad / 1,021 | Passage / 448 | Broad time | Passage time |
| --- | ---: | ---: | ---: | ---: |
| FP32 and short answers | 440 | 145 | 15.25 s | 9.51 s |
| 8-bit and short answers | 444 | 145 | 16.90 s | 11.28 s |
| FP32 and both adapters | 433 | 145 | 15.85 s | 9.01 s |
| 8-bit and both adapters | 434 | 145 | 18.45 s | 11.63 s |

The short-answer adapter changed 104 of the broad outputs at each
precision. Its 8-bit deployment answered six more questions than the
unadapted 8-bit model. Generation can end immediately on an unfamiliar
prompt. A separate local smoke test observed this case and the command
now reports it as `empty`. All 157 development generation responses were
nonempty in the original serial FP32 adapter run. The figures above are
single local passes and come from reused development data.
[Composition audit](composition.json).

## Did the adapters transfer?

The [separate blinded adapter check](ADAPTER-NOTES.md) used 816 new
groups from the same internal pool. On its primary comparison, the
short-answer adapter gained 15 and lost four on 496 generation items,
raising accuracy from 11.7% to 13.9% (+2.22 points, paired 95% interval
+0.61 to +4.03). Output length stops fell from 83 to zero. The math
subset alone remained inconclusive. The consistency adapter showed no
clear improvement on 320 option questions. The earlier 464-question
Qwen comparison and this targeted check use different populations.
Both panels are now closed. [Reproduce the evidence](../../OPERATIONS.md#verify-the-overnight-reports-together).

## CPU and GPU interface checks

On a small synthetic workload the 8-bit file was faster on CPU when
expanded at load time. The tradeoff was a higher peak resident memory
footprint, up to 726 MiB here. This is an optional local setting.
[Device checks, empty answers and memory measurements](CPU.md).
