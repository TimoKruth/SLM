# Option order affects model decisions

**Shuffling made decisions more stable.** It added just two correct answers
in the planned comparison, with 129 gains and 127 losses. This is weak
evidence for a change in accuracy. The much larger change was a drop in
answer reversals from 413 to 137 across 723 supported questions.

| Development policy | Correct / 1,021 | Changed on reversal / 723 |
| --- | ---: | ---: |
| September greedy | 293 | — |
| September mean likelihood | 353 | — |
| Ordered training, average logits | 364 | 413 |
| Shuffled training, average logits | 366 | 137 |

The same 298 unsupported questions retained the original September answers.
On 376 explicit option lists, greedy generation had 53 correct, likelihood
ranking 105, ordered training 150 and shuffled training 129. On 152 yes/no
questions the corresponding counts were 96, 96, 76 and 106. On 133 entailment
questions both trained heads scored 69 versus 80 for either September policy.
Effects differed across question types.

## Why the forward score alone is misleading

The ordered model scored 411 in forward order and 281 after reversing the
internal candidate list. Among the 133 entailment items it fell from 84 to
22. Shuffled training gave 371 forward and 366 reversed overall. Answer
slots were always mapped back to the original display. Reversal tests
sensitivity to internal position and may also disrupt order-dependent
references. The fixed primary policy averages logits before selection.
No post-hoc policy switch or promotion.

## Cost and conditions

Each arm completed 12,000 updates on 143,478 examples and 15,366,721
nonpadding tokens from 27 sources. Training took 6,742 seconds combined.
PowerWatch recorded mains power and normal temperature in all 450 samples.
The ordered and shuffled passes processed 5,284 and 4,018 nonpadding tokens
per second respectively under different system load. Other applications
were active. The throughput difference cannot be attributed to shuffling.
One transient macOS process check succeeded on a complete rescan.

The monitored evaluation took 48.5 seconds, including startup and validation.
Median latency per supported question was 13.8 ms for September likelihood,
10.3 ms ordered and 10.6 ms shuffled. Both trained models scored both
orders in a single batch. These timings exclude loading and journaling.

These are reused development data and a single seed. The retired pilot and
earlier confirmation panels were excluded. [Protocol](OPTIONS.md) and
[aggregate audit](options.json).
