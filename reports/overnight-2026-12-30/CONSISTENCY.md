# Consistency under changed option order

The earlier matched training study reduced order sensitivity through
shuffling, with little overall change in accuracy. Test a separate
continuation of the shared FP32 model on the option path only. This is
a development experiment. It does not use or reopen the 464-question
replication, the earlier challenge or the pilot.

Draw 2,400 fresh batches with the original training-only option sampler
and a new seed. Examples can overlap previous training draws. Pair each
shuffled list with its exact reverse, keeping option indices aligned to
the displayed answers. Split the rows into two updates of 2,048 padded
positions each including both views. Use mean cross entropy over both
orders plus 0.5 times the mean symmetric KL divergence between their
distributions. Freeze the shared model and train only 475,136 rank-16
residual parameters on QKV, attention output and MLP down projections in
the last four layers. One 4,800-update endpoint, 200-update warmup to
0.00015 and cosine decay to 10%, unit norm clip, AdamW. Cap training
and evaluation together at 1,320 seconds. No automatic retry.

Evaluate both orders once on the same 723 supported development items.
Use the same visible option parser, two-order mean logits and original
answer slots. Keep the 298 other routed responses unchanged. Compare
total correct first, reversal disagreement second. Include both single
orders as diagnostics, with paired wins and losses and all option types.
A single continuation cannot isolate the effect of KL from additional
training or new draws. No model promotion or external transfer claim.
