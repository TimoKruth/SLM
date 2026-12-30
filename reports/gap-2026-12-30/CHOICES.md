# Testing the choice scorer

**Keep the shared model's two-order mean.** No trained replacement added
five correct answers on both seeds. The best two-seed average of logits
changed 63 outcomes on development, with 32 gains and 31 losses. Counting
only the gains would substantially overstate the improvement.

## Development results

The shared model solved 363 of 723 choice questions. It also solved 71 of
the other 298 questions, whose outputs stayed fixed in every row. The
first two columns show correct answers out of all 1,021 questions. The
last three columns use the mean logits across seeds and only count choices.

| Scorer | Seed 1 | Seed 2 | Correct / 723 | Gains | Losses |
| --- | ---: | ---: | ---: | ---: | ---: |
| Shared model | 434 | 434 | 363 | 0 | 0 |
| Independent | 414 | 423 | 346 | 30 | 47 |
| Margin against strongest rival | 419 | 423 | 350 | 35 | 48 |
| Residual verifier | 432 | 434 | 363 | 23 | 23 |
| Verifier with hard replay | 434 | 439 | 361 | 31 | 33 |
| Gated verifier | 432 | 434 | 363 | 23 | 23 |
| Gated verifier with hard replay | 433 | 439 | 364 | 32 | 31 |

The last row stays in the sealed comparison as an exploratory test. The
gate leaves the first choice unchanged when the original lead is at least
0.8. Otherwise it chooses between the original top two after checking each
candidate separately. This required extra work on 455 of 723 development
questions. Isolating options lets the model compare features without the
other candidates in context, but also removes useful information about
alternative answers.

## Exposure and timing

Each fit used 12,491 distinct groups from 27 training sources and 49,964
draws including 37,473 repeated draws. No new facts came from Qwen. The
curriculum used an easy-to-hard first pass and spent roughly half the last
pass on difficult examples. It increased difficult draws from 33,244 to
35,344 and 35,286. Difficulty meant an incorrect prediction or a lead of
at most 0.8 over the strongest wrong option. These counts describe the
new training stage. Historical unique exposure across all pretraining
cannot be reconstructed from total token counts.

The run took 320.5 seconds, including feature extraction, eight fits of
784 updates each and supervisor checks. The eight classifiers reused
frozen question and answer representations. This saves training time and
limits what a classifier can learn. A verifier still has to encode each
candidate on a new low-confidence question.

See the [fixed protocol](PROTOCOL.md) and [audit](candidates.json).
