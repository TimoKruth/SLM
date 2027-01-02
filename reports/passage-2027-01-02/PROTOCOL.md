# Does learning to distinguish answers from the same passage transfer?

2 January 2027, base a03e1f3. The [switch study](../switch-2027-01-02/REPORT.md)
gave 98M three extra hits but six extra empty hits. Its recombined answers
could be separated by topic. Use four distinct questions from one training
passage with the same four answers in every row. Increase synchronized
training from 600 to 1,850 seconds per model. Lock two earlier predictions
to measure the learning curve on one fresh panel. This package changes
both examples and duration. It cannot isolate either effect.

## Training and chronology

Use 98M from the original joint parent with new AdamW. Repeat language,
natural dual-order choice, language, passage matching. Use the filtered
Fresh47 SQuAD training mask only for the new matching batches. Apply
retired_switch and retired_matched to training candidates and block siblings.
Exclude held passages, repeated or ambiguous questions, absent or nested
answer spans, answers copied into questions, colliding encodings and rows
over 512 tokens. Require four distinct questions and correct answers,
verbatim passage spans, one quartet per passage and at least 500 quartets.
Shuffle within passage with seed 27010280, keeping the first acceptable
combination among up to eight shuffled questions. Draw uniformly over
quartets with replacement in length batches. Use switch's shared permutation
and symmetric row and column cross entropy, one target per question.
Keep the original eight-source natural pool and 47-source language stream.

Continue 351M at switch step 4,572 with 7,609,230 tokens, verified weights,
Adam, both RNGs, learning rate and cumulative counters. Retain its three
language updates per natural consistency update. Both retain [switch
settings](../switch-2027-01-02/PROTOCOL.md), FP32, 1,024 context, double
answer weights, gradient clipping at one and seeds 27010301/27010302.

## Sealed endpoints

Use the verified masks and all inherited exclusions, retired_switch
(including diagnostic, practice and tandem inventories) and retired_matched
on siblings. Draw with seed 27010281, one per group, normalized prompt, stem
and recognized body. Use the same capacity and validity checks as switch.
Require exactly 64 fresh natural four-to-eight-way display questions from
each of aqua_rat, logiqa, medqa and race. Retire all 256. No spent specialist
frame, Qwen supervision, confirmation selection or automatic adoption.

Record full and empty-stem scores at start and chronological end. Also
save full scores at the first whole step crossing 600 and 1,200 active
seconds on each track. Align and average original and reversed logits.
Seal all journals, checkpoints, diagnostics and timing before grading.
The intermediate outcomes are descriptive only. No mid-run grading, early
selection or checkpoint substitution. Primary 98M outcome is final minus
initial accuracy with 10,000 paired within-source bootstrap resamples,
seed 30122033. Require a strictly positive lower 95% bound and at most
2% relative diagnostic macro answer loss increase. For 351M require a
verified recoverable endpoint, initial diagnostic within 0.00001 of switch
and at least 2% relative loss reduction for further research. Report empty
hits and maximum probabilities descriptively. No size or parity conclusion.

## Budget and integrity

One supervised light-monitored lease, 7,200 seconds hard wall and monotonic
cap including pacing, evaluation and 180 seconds reserved for shutdown.
Always update the less-used model until each reaches 1,850 synchronized
seconds, including the final whole step. Exclude preparation, evaluation,
pauses and checkpoint writes from allocation. Save after ten updates, every
300 active seconds and at the final step. Require verified inputs, mains,
PowerWatch, battery and thermal admission, disk and memory headroom,
no conflicts or STOP. Retain discharge pacing and rest. Stop on unsafe
conditions, integrity or numerical failure. No restart, extension or
partial decision. Reconstruct the panel, passage pool, RNG states,
scheduling, exposure, checkpoint integrity and sealed scores on CPU.
