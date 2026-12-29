# Does changing option order improve decisions?

Two Fresh47 specialists share the September initialization, a new scalar
projection, four bidirectional upper layers, the same sampled records and the
same token budgets. The ordered model receives options in the order shown
or in a fixed order for implicit labels. The shuffled model receives a fresh
uniform permutation per draw. Both score the final delimiter of each candidate
in a single forward pass. The loss is cross-entropy over candidates. Gradient
updates use original training answers only. The label always points to the
same option content, including when order changes.

The parser uses visible options, inline A/B pairs, fill-in options, yes/no
instructions and explicit entailment label lists. Strip display labels for
scoring. When an answer requires a letter, restore the original label after
selection. Position-dependent wording such as “all of the above” can be
sensitive to this representation. Keep malformed or ambiguous inputs out of
training and use the original response when parsing fails at evaluation.

Sample up to 16,000 training records per source without replacement into a
reservoir, then use eligible records with equal family mass per batch and
equal source mass within each represented family. Within each length bucket
short sequences permit larger batches. Small sources can repeat. Check
original split, held groups and exact prompt-answer pairs. The 27 supported
sources form a targeted subset of the 47-source corpus.

One 12,600-second campaign covers both 12,000-update arms. Use AdamW in
FP32, peak learning rate 0.00002, warmup over 400 updates, cosine decay to
10%, norm clip 1, 2,048 padded positions per update. No restart, extension,
adoption, intermediate selection or grading before both endpoints finish.

Evaluate on the previously used 1,021 scored development items outside the
retired pilot. Compare the September journal, September mean conditional
log likelihood of each available answer, and both specialists. Report
ordinary order, reversed order and the mean of both logit vectors, always
mapping answers back to the original display. The primary comparison is
shuffled versus ordered with two-order averaging. Also report raw agreement
under reversal, coverage and paired differences. Reuse the original journal
outside supported formats. Keep this development diagnostic separate from
any new panel and from the open-passage reader results.

Before starting this study, the unused preparation was superseded to enable
a rolling snapshot of both weights and AdamW state every 1,000 updates.
An isolated macOS process-list permission race triggers one complete rescan
of running jobs. An unsuccessful rescan stops the job. No failed training
attempt is automatically restarted.
