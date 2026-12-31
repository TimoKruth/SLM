# Prefix discrimination and grouping on the CPU

Registered 31 December 2026 for a new attempt on the shared model.
The [earlier study](../binding-2026-12-30/REPORT.md) never started.
This plan takes the comparison, endpoint, exposures, seeds, fit order,
scoring and decision rule from the [original protocol](../binding-2026-12-30/PROTOCOL.md).
Its power and deadline section is replaced in full below.
No endpoint or optimizer is inherited from the earlier attempt.

Keep all 16 rank-16 fits on one device, the MLX CPU with FP32 weights.
Compare unmodified parent and the final reloaded adapters. Preserve
the four verified unique cache frames, two losses, two grouping policies,
two seeds and two halves of 96 questions. There are 6,144 updates and
13,566 planned generations including parent and the development slice.
The primary comparison is mixed batches with versus without the extra
loss, evaluated on taught facts with both formulations changed. The
questions are spent. Any gains concern recall of particular facts.
The 30 factual development questions are reported per fit. Do not select
an endpoint from partial results or pool seeds as independent tasks.

## Resource rules

Use the stock single-attempt supervisor, light monitor, lease, memory
checks, AC guard, STOP and both deadline clocks. Cap at 10,800 seconds
total including rests, ending no later than 19:25 CET on 31 December.
Start only with the full budget left. Run at reduced CPU priority and
request single-thread numerical libraries. Do not set MLX to GPU or
change system power settings. The system GPU may be occupied by other
applications. Record its load without assigning it to this worker.

Require fresh continuous readings covering at least three minutes,
at least four samples in 90 seconds, normal thermals and AC. Start at
35% or more with nondeclining charge and 90-second flow at least −2 W.
Yield for four seconds per ten below −5 W or after a two-point loss.
Rest at or below 30%, at fair thermal state or below −15 W, resuming
only at start conditions. Stop at 25%, on missing telemetry, mains loss
or serious thermal pressure. Poll during every pause. Do not extend
the deadline, restart, substitute another backend or change the default.
Upon closure retain training and power journals and private outputs,
and publish only aggregate counts, timing, paired estimates and limits.
