# Two scratch decoders near 52 million training tokens

This post-hoc comparison uses existing development logs from the
[September 98M run](../fresh47-2026-09-18/REPORT.md) and the
[overnight 197M run](../scratch197-2026-12-31/REPORT.md).
At **52,037,463 training tokens**, the 197M model measured **1.6371**
nats per answer token. The 98M estimate is **1.6440**. Lower is better.
The difference of 0.0069 nats is too small to establish an advantage with
these different samples.

| Training tokens | 98M observed | 197M observed |
| ---: | ---: | ---: |
| 44,193,852 | 1.6753 | |
| 44,679,700 | | 1.6697 |
| 47,840,423 | | 1.6365 |
| 50,389,243 | | 1.6472 |
| 52,037,463 | | 1.6371 |
| 55,204,502 | 1.6314 | |

Each point averages the per-source answer losses equally over the same
31 source names. The original 98M average covered 46. The 98M estimate
uses a straight line in token count between the two observations above.
The 197M run ended at 52,716,294 tokens, 678,831 tokens after its last
development check. Neither run logged a development check at that endpoint.

Both runs used the same tokenizer, training seed and token-based learning
rate schedule. Filtering changed the training pool and development examples.
The shared sources covered 19,915 answer tokens per check for 98M and
16,997 for 197M. Even the nearest measured 98M point at 55.20M puts the
models in the opposite order. The sign depends on how exposure is aligned.
These observations cannot establish equivalent performance or tell which
model answers more questions correctly.

The [data](loss.json) list the shared sources, observed curves, journal
digests in 98M then 197M order, and the interpolation. To reproduce, read
only development events from each private model metrics journal through
55,204,502 tokens, take the arithmetic mean of the listed sources' answer
losses at each event and interpolate at the last 197M observation.
No model was loaded or evaluated. A direct test needs identical questions
and comparable token budgets for the two checkpoints.
