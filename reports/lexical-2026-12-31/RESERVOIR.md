# Historical reservoir boundary audit

31 December 2026, 13:59 CET. During the first lexical preparation,
SNLI exceeded the requested limit. The older sampler appends when
a drawn index equals the current length. A full reservoir must instead
discard any draw at or above the cap.

## Impact

Replayed the sampler from the [long comparison](../long197-2026-12-30/PROTOCOL.md)
and [subsequent data-policy study](../learning-2026-12-30/PROTOCOL.md).
Both paths consumed the same source stream and seed 30124000. Before
downstream task filters, the earlier sampler retained 120,592 training
records and the corrected sampler retained 120,535. That is 57 extra
records in 23 of 38 sources. The largest difference was seven in SNLI.
The corrected sampler considered 2,143,038 records from eligible
sources, selected 120,537 and removed two under the common held-out
checks.

For every source the entire corrected list matched the beginning of
the earlier list in order, by digest of prompt, answer and group. The
surplus consisted of trailing training examples. This finding concerns
sampling probabilities and reproducibility. It supplies no evidence of
held-out answers entering training. Even a small pool change can affect
later shuffling, so no numerical adjustment to prior scores is warranted.
Historical batches and scoring remain intact. The audited pools precede
additional exclusions and are never themselves evaluation panels.

[Counts by source](reservoir.json) include both code hashes.
The first command verifies published arithmetic. Replay on the original
workstation streams both source files and compares the lists privately.
No weights or predictions are read.

```sh
python3 -S -m tools.reservoir_audit
.venv/bin/python -m tools.reservoir_audit --replay
```
