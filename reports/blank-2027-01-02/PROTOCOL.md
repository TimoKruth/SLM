# Can empty questions discourage guessing from the options?

2 January 2027, base c522dcf. The [rival experiment](../rival-2027-01-02/REPORT.md)
reduced language loss without improving 98M ranking. Test whether penalizing
confident predictions from answer texts alone helps the model use the question.
Compare each model only to its own starting point. This tests a training
package with one seed. It cannot isolate the cause of a gain.

## Intervention and control

Start 98M at the original 97,539,072-parameter joint parent and fresh AdamW.
In each choice batch pair a random permutation of the full item with the
same options in the same order under an empty stem. Keep delimiters, option
text and original answer coordinates. Minimize full-question cross entropy
plus 0.5 times KL(uniform over valid options || empty-stem prediction).
The empty view has no answer target. Alternate choice and language updates.

Continue 351M from rival checkpoint 3,162 with 5,265,894 counted tokens,
exact weights, optimizer state, both RNGs, cumulative counts and learning
rate. Preserve the three language updates per choice update and the revised
paired consistency implementation. Use the same frozen training pool,
diagnostic batches and [training settings](../tandem-2027-01-01/PROTOCOL.md)
for both models, including FP32, 1,024 context, seeds 27010301/27010302,
peak rates 0.00001/0.00025, 100-step warmup, clipping at one and double
answer weights. Time and reported incremental exposure start at zero.

## Locked evaluation

Use the prior verified Fresh47 development eligibility masks and apply
retired_rival (including tandem, practice and all three diagnostic cohorts)
and retired_matched to all siblings. Keep all earlier split, external,
pilot and confirmation exclusions. Use only remaining four-to-eight-way
display items from aqua_rat, logiqa, medqa and race. Require supported,
unambiguous answer text, order-independent choices, no conflicting labels
for the same normalized stem and option set and both encodings within
context. Check exact source and group capacity before shuffling with seed
27010241. Take up to 96 per source, one per group, normalized prompt, stem
and recognized body. Require at least 240 across three sources. Retire
the entire draw. Do not select or report on confirmation or on Qwen.

Save both full and empty-stem scores before and after each fit. Use the
mean of original and reversed order logits aligned to original option slots.
Seal all journals, checkpoints and training ledger before reading ranking
labels. Primary 98M outcome is final minus initial full-question accuracy.
Use a within-source paired percentile bootstrap, 10,000 draws, seed 30122033.
Advance only for a strictly positive lower 95% bound and at most 2% relative
increase in fixed diagnostic macro answer loss. Report empty-stem accuracy,
mean maximum probability and full minus empty hits as descriptive controls.
Do not use these controls to switch answers. Advance 351M for further work
only with a verified recoverable checkpoint, matching starting diagnostic
within 0.00001 and at least 2% relative improvement in diagnostic macro
answer loss. Its ranking results are descriptive. No adoption or parity claim.

## Limits

One supervised light-monitored GPU lease. Use synchronized training time,
assigning each next update to the less-used model until each reaches 600
active seconds, with a final whole step. Exclude evaluation, data preparation,
checkpoint writes and power delays from allocation. One hard wall and
monotonic cap of 3,000 seconds including pauses, 180-second shutdown reserve.
Save after ten new updates, every 300 active seconds and at the chronological
endpoint. Require mains, fresh PowerWatch, battery and thermal admission,
memory and disk headroom, verified inputs and no competing job. Retain the
pacer and rest policy. Stop on STOP, power loss, unsafe telemetry, invalid
metrics or failed integrity. No restart, extension or partial decisions.
Replay the draw, exposure, timing decisions, optimizer and checkpoint
integrity, sampling states, sealed scores and decision rules on CPU.
