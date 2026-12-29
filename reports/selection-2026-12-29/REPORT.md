# Ranking the visible choices recovered missed answers

Ranking improved checkpoint F from **312 to 378 correct** on original
development prompts. On the matched pilot the score went from **5 to 10**.
The [protocol](PROTOCOL.md) required gains on both and a result above
uniform choice on the larger set. All three conditions held. This warrants
a check on another checkpoint. It does not establish parity with Qwen.

| Scope | Greedy F | With ranked options | Choice questions | Greedy choices correct | Ranked choices correct |
| --- | ---: | ---: | ---: | ---: | ---: |
| December pilot prompts | 5/43 | 10/43 | 17 | 1 | 6 |
| Original prompts, all | 312/1,064 | 378/1,064 | 393 | 58 | 124 |
| Original prompts, pilot identities | 10/43 | 15/43 | 17 | 2 | 7 |
| Original prompts, other items | 302/1,021 | 363/1,021 | 376 | 56 | 117 |

The last two rows partition the second. The pilot has nine ungraded
items and the full pass has 205. The original and pilot graders differ.
The matched Qwen references scored 23 and 25 on the pilot instructions.
Only the first row uses those instructions. Every non-choice answer here
was reused from the [F journals](../alignment-2026-12-29/REPORT.md).
The 1,689 candidates came entirely from displayed options. Each list
had exactly one acceptable choice under its grader. QASC requests a
letter and text but its frozen reference expects text alone. The policy
uses the training text format for that source. No grading rule changed.

## What accounted for the gain

Ranking by mean token log probability gained 70 answers and lost four
on development. Summed log probability gave 110/393, always selecting
the first option gave 101, and uniform selection would average 105.8.
The difference between 124 and 105.8 is much smaller than the 66-item
gain against unrestricted generation. Enforcing valid options explains
much of the improvement. The 16 additional math answers all came from
the one affected source, AQuA. Arithmetic generation remains unresolved.

## Throughput

The worker took 0.524 s to rank the pilot and 12.207 s to rank the full
choice subset. With warmup, a separate speed test and verification the
run took 22.716 of 600 seconds. Both PowerWatch observations showed AC and
normal thermals. These two samples give little information on variation.

For eight variable-length synthetic inputs with 32 fixed steps each,
median serial time was 951.2 ms and batched time 248.6 ms, a **3.83×**
speedup. All eight token sequences matched on every timed iteration.
This measures fixed work after warmup and ignores early stops. It
cannot predict speedup on mixed real prompts. See the [aggregate
evidence](aggregate.json) for all measurements, source and family counts.
