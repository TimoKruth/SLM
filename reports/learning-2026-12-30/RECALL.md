# What did the adapters retain?

Spreading practice across all 240 questions raised recall on the
original instruction by **101 and 111 answers** compared with finishing
one group at a time. Varying the instruction improved recall on an
unused instruction at the cost of 49 and 48 original answers. The
questions were identical in both tests. These are memorization results.

| Schedule | Original /240 | Changed instruction /240 | Both /240 | Omitted /96 | Development facts /30 |
|---|---:|---:|---:|---:|---:|
| Parent | 5 | 0 | 0 | 2 | 0 |
| Blocked | 52, 47 | 2, 1 | 2, 0 | 1, 1 | 0, 0 |
| Spaced | 153, 158 | 4, 3 | 4, 3 | 0, 0 | 0, 0 |
| Varied | 104, 110 | 104, 107 | 98, 103 | 0, 0 | 1, 1 |

Each cell gives seed one then seed two. “Both” counts the same fact
correct under both instructions in a single fit. The Varied adapters
answered the **same one** development question correctly. This changes
the routed total from 434 to 435 of 1,021, holding 991 responses fixed.
Neither seed supports a claim of useful generalization. The decline on
omitted records is a warning, with just two parent successes to lose.

On the first and last 80 facts in presentation-group order, Blocked
scored 11 and 20 in seed one, 2 and 28 in seed two. This pattern is
consistent with recency. The changing learning rate, group difficulty
and lack of intermediate probe data prevent attributing it entirely to
forgetting. Spaced removes that group order. It retains 49 to 58
answers per successive non-overlapping pair of groups across the two seeds.

## Checks and cost

The [protocol](RECALL_PROTOCOL.md) fixed 32 exposures per fact. The six
reloaded adapters each received 39,680 target tokens. Varied used 286,688
input tokens versus 330,656 with the fixed instruction. Its padding
shape stayed constant. Loss is conditional on the input. The campaign
took 702.98 seconds of 1,200, including 5,760 updates, 4,032 recall
responses and 180 development responses. Training took 98.5–101.9
seconds per fit. MLX reported 1,734–1,736 MiB peak during training.

[Public counts and paired results](recall.json) are checked with
`python3 -S -m tools.recall_evidence`. On the original machine, add
`--replay` using the project interpreter to check the private traces,
reconstruct every batch and rescore saved outputs without inference.
No adapter was adopted.
