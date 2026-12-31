# Answer positions remained untested at the decision point

31 December 2026, 18:19:51–19:14:51 CET · [Protocol](PROTOCOL.md) ·
[Verified progress](incomplete.json)

**Interrupted at the hard deadline.** All 32 readouts completed 384
updates each, for 12,288 updates. The worker saved three quarters of
the planned output sequences. Neither cohort was graded. The protocol
requires the result of both cohorts before a decision.

| Practice material | Saved prompts / planned | Readouts | Saved sequences / planned |
|---|---:|---:|---:|
| Author questions | 1,152 / 1,152 | 16 | 18,432 / 18,432 |
| Similar distractors | 576 / 1,152 | 16 | 9,216 / 18,432 |
| Total | 1,728 / 2,304 | 32 distinct | 27,648 / 36,864 |

Each cohort had four seeds, two training halves and two methods.
Counts include every saved primary sequence once. Repeated decoder
checks do not add to these counts. There is no estimate of the effect
on length stops, answer quality or throughput.

## Why the run closed

The CPU guard first slowed work at 18:43:47 and rested from 18:44:37,
when battery flow averaged −15.98 W over the recent window on AC.
The charge indicator still showed 100% then. By the last sample it
showed 95%. The guard recorded 142 run, five pace and 182 rest decisions.
These are checks at work boundaries, not exact durations. The battery
powers the whole computer. Its discharge cannot be attributed to this
worker alone.

Rest consumed the original 3,300-second allowance. The supervisor
recorded closure 45 ms after the deadline and left STOP in place.
No retry, extension or change to the default. The separate
[packing measurement](../packing-2026-12-31/REPORT.md) never started.

## Verification

The portable command checks the registration, budget, power summary
and inventory counts. On the original workstation the second command
also checks the 292 frozen inputs, fit hashes, step sequences, prompt
batch offsets, head counts and guard decisions. A single digest covers
the private inventory at closure. This is a record of the saved files,
not evidence of an independently completed evaluation. Neither command
decodes or scores answers.

```sh
python3 -S -m tools.position_receipt
.venv/bin/python -m tools.position_receipt --replay
```
