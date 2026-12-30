# Scheduling the same development workload

Compare three schedules for the same FP32 shared model on the 1,021
nonpilot development questions and 448 passage questions. Use one process,
one load, one GPU lease and a 600-second ceiling. No training or inference
on the replication sample. No timing-based stopping or reruns.

1. Process eight consecutive requests at a time as in the compact study.
2. Collect up to 128 consecutive requests. Group by route and length inside
   that window. Keep the existing eight-row and padded-position limits.
3. Use the same groups and also remove finished generation rows from every
   attention cache, retaining each row's original padding and absolute
   rotary positions.

Run the schedules in order, then in reverse order. Time each window
including tokenization and answer rendering, excluding model load, file
writes and verification. Include the first window. Compare aggregate elapsed
times across both passes on each section. Report both observations. This
is a throughput measurement for offline use, with extra waiting in a queue.
It does not measure interactive latency.

Check each returned answer, method, token count and length stop against
the saved serial reference in input order. Report every difference. Only
recommend a schedule as interchangeable here if all outputs match on both
passes. The September default and the original evaluation remain unchanged.
