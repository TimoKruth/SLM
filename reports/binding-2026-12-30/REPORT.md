# Binding study closed before training

**Unstarted, 31 December 2026 at 04:30 CET.** The
[registered study](PROTOCOL.md) required a full 3,600 seconds before
05:30, at least 60% battery, stable charge and a quiet GPU. At 04:30
the battery was at 8% and the 90-second mean system GPU use was 99.43%.
The plan directory was closed with STOP. It had only a plan before
closure. No authorization, worker, fit, evaluation, retry or extension.

## Preparation

The protocol was registered on 30 December at 22:33 CET in a74439b.
Before freezing the plan, afb2496 added an exact duplicate-frame check.
The preparation at 03:20 CET on 31 December used code at ba3af81,
verified 240 study inputs and checked the original Fresh47 inputs.
The [preparation summary](preparation.json) records the local plan
digest, exposures and intended design. Its counts are planned work.

Both 96-question halves contained 24 author, 24 director, 24 year,
16 country and eight composer questions. The taught answer trees
contained 138 and 131 branching positions summed over the examples.
All four duplicate frames matched in token IDs and label masks. Each
round had matched exposure under mixed and same-type grouping for
both seeds. This demonstrates feasibility of the batch construction.

## Why the study did not run

During the 22:30–04:30 monitoring window, all 1,284 valid PowerWatch
readings were on AC. The battery fell from 50% to 8%, reaching a low
of 5%. The maximum interval including window edges was 36.2 seconds.
On 373 samples the battery supplied more than 5 W despite AC. During
03:20–04:30, covering the prepared window, charge stayed between 7%
and 9% across 273 readings. These are whole-machine observations.
They do not assign power consumption to a process. No system power
settings were changed.

## Decision

Zero of 16 planned adapters and zero of 6,144 updates ran. No model
outputs were collected, including for the parent. There is no estimate
of the effect of same-type batches or prefix discrimination, and no
measured speed or peak-memory change. Keep the September default.
Any future attempt needs an independent registration, a new deadline
and a fresh power check. The original 192 questions remain spent.
