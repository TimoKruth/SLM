# First 197M training round from scratch

The 26-layer decoder completed **28,834 updates on 52,716,294 nonpadding
target tokens**. The first round met the [protocol](PROTOCOL.md) criterion for
considering further training. It leaves the model-size question open.

## What ran

The supervisor started on 31 December 2026 at 20:28:41 CET. While waiting,
the battery fell to 33% on the 65 W supply. Training began at 22:09:50 after
charge recovered to 60% and the GPU became available. The final save and
verification completed on 1 January 2027 at 06:58:05 CET, inside the two-minute
shutdown reserve before 07:00. No retry, extension or checkpoint substitution.

One seed, 20260916, initialized all 26 causal layers, the tied token embedding
and a fresh training state. The 196,648,704 parameters exclude the two
auxiliary heads used in the earlier depth study. Training used the original
train-only tokenizer and a filtered pool of 2,342,984 training records.
All 47 sources and 13 families contributed. Historical models remain unchanged.

## Learning on the fixed development batches

Each check used 124 packed sequences covering 16,997 answer tokens. Each of the
31 sources with eligible development data received equal weight after averaging
its answer-token losses. The [aggregate](training.json) records all 18
measurements, source counts and losses, training exposure and checkpoint hashes.

| Update | Training tokens | Mean answer loss in nats |
| ---: | ---: | ---: |
| 0 | 0 | 9.81079 |
| 1,980 | 3,614,824 | 3.41514 |
| 10,610 | 19,379,814 | 2.03705 |
| 26,160 | 47,840,423 | 1.63654 |
| 27,555 | 50,389,243 | 1.64718 |
| 28,460 | 52,037,463 | 1.63708 |

The last scheduled measurement at 06:45:26 was 8.17371 nats below
initialization. All 31 source averages decreased relative to step zero.
The last three readings were close, so improvements had slowed on this
diagnostic. The final checkpoint contains 374 more updates and has no separate
loss measurement. No generated answers, confirmation scores or Qwen results
were collected. These repeated batches are small, with replacement and uneven
source coverage. One trajectory cannot estimate seed variability, unseen
accuracy, a size effect or a confidence interval for that effect.

## Power and recovery

The 31,694.606 seconds from admission through verification averaged 1,663
training tokens per second including diagnostics and saves. Peak sampled MLX
memory was 10.14 GB. PowerWatch recorded 2,113 observations on AC, all at
normal thermal pressure. Mean system GPU use was 82.27% and CPU use was
20.37%. Other work shared the machine, particularly after 06:00, so the rate
is specific to this window. The worker paced 47 times without a full battery
rest. Charge stayed at or above 60% during training and ended at 100%.

There were 122 saves. The latest two remain private. The endpoint is
`checkpoint-0028834` under `runs/scratch197-2026-12-31/model/`. The
[CPU audit](../../tools/scratch_report.py) checked the frozen plan, tensor
structure, finite FP32 weights and Adam moments, optimizer step and learning
rate, and replayed all sampler draws to reproduce per-source token totals
and the final RNG state. It did not restart training or test a live resume.

Reproduce the aggregate on the research Mac from the project root using
`.venv/bin/python -m tools.scratch_report`. The [preparation record](preparation.json)
identifies the inputs and configuration. Training code was registered at
`04038a3`. There were no protocol changes during the run.

## Decision

Keep the checkpoint for a future controlled comparison. To test the effect
of depth, use a 12-layer control on the same filtered records, token budget
and optimizer schedule, then evaluate both on fresh groups with the same
decoding procedure. The September baseline had much more exposure and
different data eligibility. No model was promoted or further run authorized.
