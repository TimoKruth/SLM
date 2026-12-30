# A change of question wording and a faster training path

**Varied instructions made memorized answers less sensitive to prompt
changes.** On a second set of 240 training questions, the Varied adapters
answered 100 and 93 correctly after both an instruction change and a
question rewrite. The matched Fixed adapters answered 4 and 6. All
Fixed successes on that comparison were also correct under Varied.

| Probe | Parent | Fixed, seeds 1 / 2 | Varied, seeds 1 / 2 |
| --- | ---: | ---: | ---: |
| Original wording | 6 | 164 / 165 | 124 / 128 |
| New instruction only | 1 | 9 / 12 | 126 / 123 |
| Rewritten question only | 6 | 117 / 121 | 100 / 106 |
| Both changes | 1 | 4 / 6 | 100 / 93 |
| Correct in all four forms | 0 | 3 / 5 | 85 / 84 |
| Omitted controls out of 96 | 2 | 0 / 0 | 1 / 0 |

All rows except the last are out of 240. The same questions recur in the
first five rows. Training with four instructions sacrificed 40 and 37
original answers and 17 and 15 answers on rewrites under the original
instruction. The largest gain came from varying the instruction. There
was no improvement on omitted facts. This is a tradeoff in how reliably
the model recalls what it studied.

The [protocol](CACHE_PROTOCOL.md) selected only original training
questions, with no overlap in group, normalized prompt or answer with the
first 240. Each adapter saw its questions 32 times. The prompt rewrites
are simple rules, dominated by changes to “what is” (96) and “in which”
(47). They can change meaning or yield awkward English. No human checked
semantic equivalence. There is no evidence here of broader reasoning or
of acquiring facts absent from training.

## Matched timings

The cached path saves the FP32 activations after the six frozen blocks
for each training record and instruction in a fit. The Varied cache
holds 960 rows at 127 positions each, about 357 MiB. Direct controls use
the same seeds and the same batches. Order was reversed for seed two.
Times include cache construction, updates, guards and step journaling,
and exclude final saving, reloading and evaluation.

| Seed | Build included (s) | Cached (s) | Direct (s) | Rate ratio | Peak MLX cached / direct (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 3.16 | 85.24 | 102.39 | 1.20× | 2,003 / 1,735 |
| 2 | 3.15 | 82.00 | 100.90 | 1.23× | 2,009 / 1,735 |

Training time fell by 16.7% and 18.7%. All 2,112 paired probe outputs
agreed, including text, token count and stop status. **The numerical
paths differ.** All 36 adapter tensors differed on both seeds. Maximum
absolute parameter differences were 2.42e-7 and 2.01e-6. Of 960 losses,
782 and 780 differed, by at most 1.91e-6 and 1.67e-6. Gradient norm
differences reached 3.15e-5. Direct and cached fits represent two seeds
in total. Neither changed any default. Gains depend on repeated inputs,
unchanging prefix weights and available memory. One-off batches cannot
amortize the cache. System load varied, including concurrent CPU checks.

The supervised campaign used 706.727 of 1,200 seconds, including the
parent, six fits, 5,760 updates and 7,392 responses. PowerWatch logged 47
samples on mains at normal thermals. [Aggregate and paired checks](cache.json)
include both implementations separately.
