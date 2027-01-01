# The 197M decoder reached 100 million tokens

On 1 January 2027 the 26-layer model resumed from 52,716,294 tokens at
09:41:54 CET. Its first complete update over the target was **step 54,691
at 100,001,612 tokens**, exactly the CPU prediction. The controller finished
at 15:37:58. The parent checkpoint is intact. This continuation added
25,857 updates and 47,285,318 training tokens in 5 h 56 min. It used the
original optimizer moments, token schedule and sampler stream without a
second warmup or any retry.

The [CPU audit](../../tools/hundred_report.py) checked the plan, restored
step, monitoring counts, cumulative source counts, terminal RNG state,
weights, AdamW moments and final learning rate. It independently replayed
the remaining sample order. The two latest recovery points remain private.
The benchmark endpoint is `runs/hundred-2027-01-01/model/checkpoint-0054691`.
See [training.json](training.json) for the hashes, all 47 sources and 13
families, resource observations and all 11 interim development measurements.
Reproduce with `.venv/bin/python -m tools.hundred_report training`.

Training averaged 2,213 nonpadding tokens/s including the 82 saves and
development checks. Sampled MLX usage peaked at 10.14 GB. All 1,424
PowerWatch samples were on mains with normal thermal status. Charge
declined from 100% to 61%. The worker paced 906 times, with no full rest.
The machine's reported AC power mode changed during the window. Timing
is observational and does not isolate a model-size effect.

The last scheduled development check at 96,474,204 tokens gave a mean
answer loss of 1.48195 on the fixed 31 sources, compared with 1.63708
on the last check of round one. There is one seed and repeated exposure
to these diagnostic batches. Use the [paired protocol](../matched-2027-01-01/PROTOCOL.md)
for endpoint assessment. No best-checkpoint selection, adoption or
extension. Training followed the [registered plan](PROTOCOL.md).
