# Pooled choice ranking and continued learning · 2 January 2027

Does emphasizing the strongest wrong choice improve the 98M joint ranker
on unused internal development groups? Separately, can the 351M model
continue learning after restoring both streams and AdamW? Base revision
16c3139. Commit and hash the implementation and selection before fitting.
Use one chronological endpoint per track, one seed each. Neither the prior
98M update nor a best intermediate snapshot is eligible.

## Intervention

* 98M starts again at the original 97,539,072-parameter joint weights with
  new AdamW. On choice updates, average the two order-restored logit vectors
  for each question. Minimize cross entropy on their mean plus 0.5 times
  softplus of the largest incorrect mean logit minus the correct one. This
  rewards agreement with the deployed decision and penalizes close rivals.
  Alternate language and choice updates. Compare to its own initial state.
* 351M starts at tandem checkpoint 2108 (3,523,049 counted tokens), including
  model weights, optimizer moments and step, language and option-order RNGs,
  source and objective counters. Keep its three language updates per choice
  update, per-view cross entropy and 0.25 symmetric Jensen-Shannon penalty.
  Continue the original learning rate schedule at cumulative exposures.
* Use the [tandem recipe](../tandem-2027-01-01/PROTOCOL.md) for all remaining
  training settings, seeds 27010301/27010302, FP32, 1,024 context, both
  peak rates, warmup, clipping, family sampling, doubling answer weights,
  shuffling and reversing options. Require the exact prior training mask
  and pool. The comparison cannot isolate size or the objective alone.

## Data and decision

Inherit the pinned Fresh47 split, group, prompt, stem, practice, external,
pilot and confirmation filters. Apply retired_tandem and retired_matched
before a new draw. Use only previously eligible masked dev rows. Reproduce
the unfiltered September, scratch197 and tandem seed-991 diagnostic draws,
including any sampled overflow record. Exclude these groups, prompts,
passages and choice stems from the ranking panel. Keep the same tandem
diagnostic batches for monitoring only. No ranking labels enter updates.

Use the same eight source candidates with four to eight options, quality and
encoding rules. Exclude conflicting references for identical stems and
option sets. Shuffle eligible candidates with seed 27010211. Take up to 64
per source with distinct groups, normalized prompts, stems and recognized
passage bodies. Require at least 200 across five sources. Retire this panel.
Save initial and final dual-order logits from both models, seal all four
journals and checkpoint hashes, then open ranking labels. No confirmation,
external scoring, Qwen inference or teacher data.

Primary endpoint for 98M is the within-model change in correct choices.
Use 10,000 paired within-source bootstrap resamples, seed 30122033.
Advance only for a strictly positive lower 95% bound and no more than a
2% relative increase in macro diagnostic answer loss. For 351M require
a recoverable final checkpoint, matching starting diagnostic to within
0.00001 of the prior endpoint and at least a 2% relative fall in macro
answer loss. Its ranking change is descriptive. No adoption or parity claim.

## Limits

One monitored worker, alternating the least-used track until each reaches
900 seconds of synchronized training, allowing only the final whole update
to cross that target. The two clocks start at zero for this stage. Exclude
evaluation, data preparation, safety delays and checkpoint I/O. Hard cap
4,200 seconds by wall and monotonic clocks, including all pauses. Preserve
180 seconds of shutdown reserve. Require exclusive GPU lease, verified
inputs, fresh PowerWatch, AC, normal thermals and battery admission. Use
the unchanged battery pacer. Stop on STOP, lost power, unsafe telemetry,
resource pressure, nonfinite training or failed integrity. No retries,
extensions or partial decisions. Save early, every 300 active seconds
and at completion. Audit allocation, exact draws, optimizer, RNG states,
monitor counts, checkpoint hashes and sealed scores on CPU.
