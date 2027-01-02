# Does matching four questions to four shared answers improve ranking?

2 January 2027, base afd884f. The [blank experiment](../blank-2027-01-02/REPORT.md)
reduced confidence without improving 98M accuracy. Here every answer in a
training quartet is correct exactly once. An options-only rule cannot solve
more than one of four by selecting the same answer each time. The primary
test uses untouched natural questions with their original distractors.

## Training

Start 98M at the 97,539,072-parameter joint parent with fresh AdamW.
Repeat language, natural choice, language, quartet. Natural choice uses the
same two-order consistency loss as the continued 351M. For quartets use only
the existing frozen training pool. Group within source and approximate length,
shuffle with seed 27010270 and partition without replacement into fours.
Keep four distinct normalized stems and four distinct correct texts, no
normalized answer copied verbatim into any stem, no answer shared with
another item's original options, and four encoded rows each at most 512
tokens. Require at least 500 quartets from four sources. Draw sources
uniformly and quartets uniformly within source with replacement. Shuffle
the four correct texts once per quartet, using identical order for all four
questions. Mean the cross entropies for predicting the correct answer given
a question and the correct question given an answer. Count one target per
question. Cross-item negatives may be ambiguous or easier than real ones.

Restore 351M from blank checkpoint 3,866 at 6,431,498 tokens with its
weights, AdamW, two RNGs, cumulative counts and learning rate. Keep its three
language updates per natural choice update. Both use the [tandem settings](../tandem-2027-01-01/PROTOCOL.md),
including FP32, 1,024 context, seeds 27010301/27010302, warmup over 100
steps, peaks 0.00001/0.00025, clipping at one and double answer weights.
Use the corrected consistency gradient from rival. No Qwen supervision.

## Endpoints

Use the [blank protocol](../blank-2027-01-02/PROTOCOL.md) with the verified
training and development masks. Apply retired_blank (including tandem,
practice and the diagnostic cohorts) and retired_matched to all siblings.
Keep all inherited confirmation, pilot and external exclusions. Draw 64
fresh 4–8 option display items per source from aqua_rat, logiqa, medqa and
race after capacity checks, seed 27010271. Require all 256, one per group,
normalized prompt, stem and recognized passage. Retire the entire panel.

Seal all scores for full and empty questions, diagnostic logs, training
ledger and final checkpoints before reading ranking labels for scoring.
Average aligned original and reversed order logits. Measure 98M final minus
initial accuracy with a paired within-source percentile bootstrap (10,000
draws, seed 30122033). Advance 98M only if the lower 95% bound exceeds zero
and macro diagnostic answer loss rises at most 2%. For 351M require verified
recovery, initial diagnostic within 0.00001 of its parent and at least 2%
relative reduction in macro diagnostic answer loss. Report empty accuracy,
mean maximum probability and full minus empty hits descriptively. One seed,
no causal attribution, confirmation tuning, Qwen comparison or adoption.

## Timing and safeguards

One single-use light-monitored lease, 3,000 seconds hard wall and monotonic
cap including pauses and 180 seconds reserved for shutdown. Give each track
600 synchronized training seconds with last whole step, always dispatching
to the less-used track. Exclude preparation, evaluation, checkpoint writes
and pacer delays from the split. Save after ten new updates, every 300 active
seconds and at the chronological endpoint. Require mains, fresh PowerWatch,
battery discharge and thermal guards, memory and disk headroom, verified
inputs, exclusive access and no STOP. Keep the existing rest policy. Stop
on unsafe conditions, integrity or numerical failure. No retries, extensions
or decisions on incomplete results. Audit on CPU by reconstructing the draw,
quartets, sampler states, exposure, timing, checkpoint integrity and scores.
