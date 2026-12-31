# Strict source bounds for the choice study

31 December 2026. This is a new registration and private run directory.
Use the [original protocol](PROTOCOL.md) in full, including the primary
contrast, thresholds and resource rules. The 1,200-second budget for this
attempt must end by 18:30 CET. No fit or inference was performed under
the [earlier preparation](preparation.json), closed with STOP at 13:58.

The December sampler appends when the randomly chosen index equals the
current list length, even after the list reaches the cap. SNLI retained
3,507 examples after filtering. For the new attempt use the same stream
of draws and replace **only** indices 0 through 3,499 when full. Discard
every larger draw. Check the bound both before and after the held-out
exclusions and task filters. Keep the historical sampler and all older
artifacts unchanged. Record the size of the discrepancy in the historical
reservoir separately. It concerns a sample of training data. It does not
by itself establish any change in evaluation answers.
