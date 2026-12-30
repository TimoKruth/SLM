# Does ordering help on the strongest data policy?

On the filtered and interleaved queues, ordering gained three and four
development answers. Test whether the same change helps with the original
sampling policy. This is a development follow-up chosen after seeing Raw,
Clean and Ordered, before opening the new internal panel. No result can
change the panel, the selected candidate, or the default.

For each of the two existing Raw seeds, reload the unmodified shared
network and compute the starting choice loss on each of its 1,600 frozen
training batches. Apply the same within-window curriculum as Ordered.
Keep every choice batch and its option permutation intact. Only rearrange
choice batches within each consecutive 400-update window, from easiest
to hardest. Preserve all non-choice slots, source counts, weights at
initialization, learning rate, optimizer settings, recovery snapshots and
final evaluation. The original Raw endpoint is the seed-matched control.
The only changed input to training is batch order.

Score both final endpoints on ordinary development and the small recall
diagnostic. Compare choices and overall accuracy with paired within-source
intervals. Check whether each seed improves choices without reducing
overall hits or span hits. Report regressions and length stops. Two
seeds on reused data cannot support a transfer claim. No further use
of prior panels, confirmation or benchmark LLMs. No adoption.

One supervised attempt of at most 900 seconds, including training loss
measurement and all evaluations. Admit only if the entire cap fits before
21:00 CET, otherwise skip. No retry or extension.
