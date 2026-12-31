# Does scaling the selector prevent collapse across new seeds?

31 December 2026. A separate development study prompted by the
[paired author results](../author-pairs-2026-12-31/REPORT.md). The first
selector learned the requested mapping on one seed. On the other it
almost always put all the weight on the first question. Scaling a dot
product by the square root of its input width might help by reducing
the magnitude of early logit changes.

## Primary intervention

Reuse the spent 192 author questions, halves, matching schedule,
teacher forcing, four frames, frozen 12-layer parent, vocabulary,
marker and field embedding definitions, loss, optimizer, learning
rate, initialization, batch size, clipping and training durations
from the [paired author protocol](../author-pairs-2026-12-31/PROTOCOL.md).
No new draw. Compare its original learned gate to an otherwise identical
learned gate dividing both logits by √768 **before** softmax. No
direct supervision of slot selection. Every fit has 714,240 trainable
values. Use six new seeds 311231 through 311236. On odd seeds train
ordinary then scaled for each of halves A then B. On even seeds reverse
that order. Use the same initialization and batches within each pair
of fits. Each of 24 fits takes 384 updates and is evaluated only after
final save and reload. Record both gate distributions for every fit.

Primary outcome is stable routing. A seed passes if **both** halves
put at least 90% on the requested slot for **each** marker. Count
passing seeds, paired gains and losses and report exact two-sided
binomial sign probability among discordant seeds. Six seeds are a
small study even with many questions. Secondary outcomes per seed
are response accuracy, wrong-author substitutions and pairs solving
all four requests. Use the same taught and omitted sets, three forms,
16-token greedy limit and normalization. Give paired 95% intervals
from 10,000 resamples within half for fully correct pairs on changed
wording with a new partner. Do not pool responses or seeds as if the
questions were new.

Consider scaling promising for further study only if at least five
seeds pass, there are more passing seeds than under ordinary training,
the median change in fully correct pairs is positive, and the total
number of wrong-author substitutions on the primary question form
decreases across the six paired comparisons. Reusing the questions
can favor this design. No claim about unknown facts, independent
transfer or production adoption.

## Shared prefix and integrity check

Keep the identical batches of eight prompts. For each batch compute
the frozen causal prompt states and attention keys and values once,
then branch into separate greedy decodes for the 24 reloaded readouts.
Never share generated continuations across different readouts. Release
the cache before the next batch. Run the existing full decoder on
every twelfth batch starting at zero for **all 24 fits** and require
identical token IDs and stop lengths. Abort on any discrepancy. This
is a correctness cross-check, not an additional scored pass or a
best-of selection. Record synchronized timings for both methods on
those same batches, alternating which runs first on each checked
batch. Include prompt computation in each, exclude the shared text
tokenization, file writes and scoring. This is a local multi-readout
measurement, not a single-user speed claim. Compare every recorded
answer, including length stops, under the same policy.

One separate supervised CPU attempt, 5,400 seconds including setup,
checking and rests, ending by 19:25 CET. Require the full budget and
the [CPU reserve rules](../binding-cpu-2026-12-31/PROTOCOL.md).
No overlap with other campaigns, retry, extension, Qwen call, GPU
switch or default change. Preserve private journals and all outcomes.
