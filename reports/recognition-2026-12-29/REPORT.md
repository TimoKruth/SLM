# Does the network recognize arithmetic answers?

The base model solved both questions in **11 of 256 pairs** given four
candidate completions per item. The same candidates scored without the
question produced 14 complete pairs. These choices were constructed using
the correct number, so this diagnostic cannot measure free generation.

| Checkpoint | Correct / 512 | Both / 256 | Both without question | Both after subtracting prior | Operand selected / 512 |
| --- | ---: | ---: | ---: | ---: | ---: |
| September | 118 | 11 | 14 | 7 | 224 |
| A | 115 | 12 | 10 | 7 | 234 |
| B | 49 | 6 | 18 | 28 | 404 |
| E | 53 | 6 | 16 | 19 | 400 |

Conditional scoring did worse than the no-question control on individual
items in every arm. Uniform guessing would average 128 correct and 16
complete pairs. The short-answer variants frequently preferred a number
already in the question. Subtracting the prior improved pair counts in
B and E but neither reached 128 individual items. The same underlying
problems appear in two formats. Treat pair counts as descriptive.

## Fixed-work timing

On the September model, scoring the same 64 completions took a median
370.3 ms individually, 118.8 ms in batches of eight and 103.6 ms in
batches of 32. The largest batch was **3.57 times as fast** as individual
scoring. Each size was warmed and measured three times in rotated order.
All scores passed the [numerical tolerance](PROTOCOL.md). These timings
apply only to this short-answer scoring kernel. Generation and training
have different costs.

The four monitored phases completed in 44.782 seconds including checks
under the 480-second cap. Three PowerWatch observations showed mains
power and normal thermals. [Aggregate evidence](aggregate.json) includes
the complete breakdown and raw timing samples. No weights changed.
