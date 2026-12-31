# Pack active continuation rows across readouts

31 December 2026. CPU engineering comparison. The [shared prompt
decoder](../scale-2026-12-31/REPORT.md) saves prefill work, but each
readout still runs the frozen backbone separately until the final
row of its batch stops. Test whether a small group of readouts can
share further work without changing a single greedy continuation.

## Workload and correctness

Use the frozen 12-layer shared backbone and the 24 saved readouts of
the [selector study](../scale-2026-12-31/REPORT.md), in the study's
original order. Lock all weight hashes. Use 13 synthetic batches
of eight structured two-field requests including a visible A or B
marker. Generate only invented questions about numbered objects from
a deterministic function. Vary prompt lengths. No benchmark inputs,
practice questions, targets, answer selection, reranking or grading.

Compare the current shared prompt decoder against the new packed path.
Both process exactly one prefill per batch, the same fields, all 24
readouts and the same 16-token greedy and stop rules. Use groups
of four readouts for the packed continuations. Within a group a
backbone row can represent several active requests only when their
original prompt row and entire generated histories are identical.
Exclude stopped rows from the next backbone pass. Keep each head's
own fields and output sequence. Track the number of backbone rows
needed after prefill for both algorithms. Reconstruct the expected
counts from generated token histories during the audit.

Use batch zero once per method as a warmup. Then use batches one
through twelve once per method, alternating order with the current
method first on odd batches. Validate **all** outputs including
warmup. A single unequal token or stop length closes the attempt
with no speed claim. Keep raw token IDs private. Record synchronized
wall times including prefill and continuation generation, excluding
model setup, field encoding, input tokenization, memory counter
reset, comparison, counters and file writes. Retain guard checks
inside both methods. Start each measured method after releasing
the previous call's work and clearing the MLX cache. Reset the MLX
peak memory counter each time, record total peak including weights.

## Decision and budget

Primary ratio is summed current time divided by summed packed time on
the 12 measured batch pairs. Report median ratio, paired wins, both
execution orders, backbone rows and peak MLX memory. Require exact
outputs, a total ratio at least 1.10, at least nine faster batches
and packed peak no more than 2 GiB to recommend the opt-in path for
this workload. This does not imply a single-chat improvement, a
GPU speedup or a quality change. Do not change any frozen path or
default. Pure per-row readouts only. No cross-request state.

One supervised CPU attempt, light monitoring, with 1,200 seconds
available before 19:25 CET. Include setup, warmup, measured calls,
rests and correctness checks. Retain mains, PowerWatch, lease, STOP,
memory, thermal and [reserve rules](../binding-cpu-2026-12-31/PROTOCOL.md).
No campaign overlap, retry, extension, external model or GPU switch.
