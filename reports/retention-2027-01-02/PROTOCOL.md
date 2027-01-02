# Can the original ranker protect correct decisions during further training?

2 January 2027, base f60b8e1. [Passage matching](../passage-2027-01-02/REPORT.md)
reduced 98M diagnostic loss while losing 19 of 256 hits. Train only on
natural examples this time, using the original 98M joint model as a fixed
teacher on training questions. Keep the 351M learning trajectory intact.

## Intervention

Initialize the 98M student from the original joint parent with fresh AdamW.
Alternate the unchanged language and natural choice streams. On choice
updates use the two existing opposite permutations of the original
distractors. The frozen parent receives the same inputs. Average its
aligned logits over each pair, then softmax at temperature one. For each
student view minimize cross entropy to a blend of this distribution and
the true one-hot answer. Give the parent weight 0.75 if its pooled prediction
is correct on the training example and 0.25 otherwise. Use no other ranking
penalty. Include the teacher forward pass in the small model's time.
Verify its weights against the frozen joint file after training.

Restore 351M from passage step 6,778 with 11,284,788 cumulative tokens,
AdamW moments, learning rate, counters and both RNGs. Use its original
three language updates per natural consistency update. Both models retain
the [passage settings](../passage-2027-01-02/PROTOCOL.md) including FP32,
1,024 context, double answer weights, seeds 27010301/27010302, warmup over
100 steps, clipping at one and peak learning rates 0.00001/0.00025.
Keep the verified 47-source language and eight-source natural choice
training pools. No synthetic choices or Qwen supervision.

## Evaluation and decision

Take 96 AQuA-RAT, 80 RACE, 24 MedQA and 24 LogiQA groups. The previous
64 per source is impossible. Apply the passage eligibility rules on
the verified Fresh47 development masks, with retired_precision and
retired_matched on all siblings. Keep the diagnostic, practice, external,
specialist, pilot and confirmation exclusions. Require supported and
unambiguous four-to-eight-way display items, one per group, normalized
prompt, recognized body and stem. Check each source's capacity before
shuffling with seed 27010311. Require all 224 and retire the whole panel.

Average aligned original and reversed logits for each question. Record
full and empty-stem scores at start and chronological end. Save blind
full-question scores at the first whole step crossing 600 and 1,200 active
seconds per model. Lock all journals, checkpoints, diagnostics and the
ledger before grading. No intermediate selection. Report empty accuracy,
mean maximum probability and full minus empty hits descriptively.

The 98M primary endpoint is final minus initial accuracy. Require a
strictly positive lower 95% bound in a paired within-source percentile
bootstrap (10,000 draws, seed 30122033) and at most a 2% relative increase
in fixed macro diagnostic answer loss to qualify for further research.
For 351M require verified recovery, starting diagnostic within 0.00001
of the parent and at least 2% relative reduction in diagnostic loss.
No automatic adoption. The study has one seed and an unequal source mix.
It cannot isolate the effect of the teacher from the change in training
data or establish a size advantage, confirmation performance or Qwen parity.

## Limits

One light-monitored supervised GPU lease. Allocate 1,850 synchronized
training seconds per model, dispatching each next whole step to the
less-used track. Exclude preparation, evaluation, checkpoint writes and
pacer delays. Hard cap 7,200 seconds by wall and monotonic clocks including
pauses and a 180-second shutdown reserve. Save after ten updates, every
300 active seconds and at the chronological endpoint. Require mains,
fresh PowerWatch, battery and thermal admission, disk and memory headroom,
verified inputs and no competing jobs or STOP. Retain pacing and rest.
Stop on unsafe resources, integrity or numerical failure. No restart,
extension or partial decision. Reconstruct the panel, scheduling, exposure,
samplers, checkpoint integrity and sealed scores on CPU.
