# A faster way to study factual recall

31 December 2026, 15:30:52–15:38:19 CET · [Protocol](PROTOCOL.md) ·
[Aggregate](aggregate.json)

**The persistent prompt signal failed its advancement rule.** When both
the header and wording changed, it lost eight correct answers on one
seed and gained one on the other. The local control was itself a new
neural readout. Its 48 and 36 hits are worth investigating on other
facts. This remains a test of practiced questions. The shared vocabulary
projection generated all answers without a lookup table or candidates.

| Readout | Seed | Original | Header | Wording | Both | All four | Wrong taught | Wrong omitted |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Local | 1 | 70 | 76 | 52 | 48 | 36 | 107 | 162 |
| Persistent | 1 | 60 | 59 | 42 | 40 | 32 | 100 | 132 |
| Local | 2 | 70 | 64 | 41 | 36 | 26 | 102 | 142 |
| Persistent | 2 | 50 | 56 | 33 | 37 | 25 | 88 | 119 |

Every cell counts items out of 192, combining two complementary
adapters by the fact each was trained on. Wrong counts cover incorrect
responses matching a taught target under both changes. Omitted accuracy
was zero on every form. No probe hit the 16-token limit. **Each adapter
scored 0/30** on separate factual development items. One development
answer on persistent B, seed two, reached 256 tokens. All others stopped
earlier. See the aggregate for per-type and per-adapter detail.

The persistent path gained nine and lost 17 relative to local on seed
one, −4.17 points with a 95% interval of −9.38 to +1.04. It gained 14
and lost 13 on seed two, +0.52 points [−4.69, +5.73]. The 10,000 paired
resamples stayed within question type. Both seeds saw the same items.
The [word-count control](../memory-2026-12-31/REPORT.md) shows that the
changed forms can preserve enough vocabulary to identify the subject.
Neither the primary result nor the exploratory comparison with
[binding](../binding-cpu-2026-12-31/REPORT.md) establishes transfer.

## Work and cost

Each readout used 712,704 trainable values over a frozen network. Each
half had 96 questions, four headers, 32 exposures per question and 384
updates per fit. Half A processed 100,224 tokens and 16,256 supervised
targets per fit. Half B processed 100,288 and 15,808. The full run used
3,072 updates and 6,384 greedy generations.

The two caches occupied 11,824,128 bytes each. Preparing them took
22.04 seconds. All eight fits together spent 46.50 seconds in their
update loops. With setup included that is about 44.8 updates/s. The
447.00-second end-to-end time includes loading, checks and evaluation.
The binding campaign used a different architecture, learning rate,
number of fits and cache design. Direct speed or score comparisons
cannot isolate any one change. The highest MLX fit peak was 431.75 MiB.
All 30 PowerWatch readings showed normal thermals on AC. The battery
rose from 52% to 54% without pacing. Mean CPU and GPU load was 26.58%
and 88.47% system-wide. All neural work here used MLX CPU.

```sh
python3 -S -m tools.day_evidence readout
.venv/bin/python -m tools.day_evidence readout --replay
```
