# Does varying the instruction help on new wording?

This one-seed development screen isolates instruction wording in the
[short-target experiment](../screen-2026-12-29/PROTOCOL.md). The user
delegated the experimental choices. The new combined cap is 1,800 seconds
from admission through training and development evaluation, including
preflight and final checks. No retries, extension, adoption or confirmation
inference. The post-run CPU audit is separate.

## Assignment

Reuse the audited A (ordinary continuation) and B (one short instruction)
checkpoints and their original and revised responses. Train E once from
Fresh47 checkpoint 0215720 using the same monitored worker, FP32 AdamW
schedule, seed 20261229 and 1,000 updates as B. The [preparer](../../wording/design.py)
replays the earlier audit and compares B's packed records to A's. Keep all
16,471 record occurrences, including the 35 packing fallbacks, and preserve
the loss mask, answer tokens, positions and total of 1,802,712 prediction
targets. This is full-sequence training, so the instruction tokens themselves
are also prediction targets.

At the 358 shortened occurrences, cycle within each source through
“Give only the …”, “Show just the …”, “Write down only the …” and
“Please return the … only”. Keep each source's original requested type
(exact option text, final number, final expression or short answer).
Check transformed pairs against the corpus and holdouts. Group membership
and the split are inherited unchanged. Hold out two suffixes from training,
“Please respond with just the …” and “Your reply should contain the …
and nothing else”. Check the exact suffixes against the original training
questions. This tests instruction transfer on previously studied questions.
It cannot establish novel problem solving or general reasoning quality.

## Endpoints fixed before launch

For each model generate one answer per held-out instruction on the same
128 development problems, 32 per math source. E also receives the revised
math prompts and all 1,269 original development prompts (46 sources,
13 families, 1,064 scored and 205 external, no direct HotpotQA holdout).
This totals 2,165 new answers. Use fresh-cache greedy generation, 256
output tokens, 60 seconds per task, and the same [answer policy](../../screening/policy.py)
across arms. Count very short misses (at most two tokens), repeated
six-word sequences appearing at least five times at cutoff, per-source
accuracy and paired gains and losses. Keep the two wordings paired by
question. Never treat them as 256 independent problems.

The primary endpoint is the count correct under **both** held-out instructions.
E qualifies for further replication only if, relative to B, it

- increases this count and loses no correct answers in aggregate on either wording,
- produces no more very short misses or repetitive cutoffs summed over both wordings,
- preserves original-prompt math accuracy and loses at most one percentage
  point of unweighted mean accuracy over the 34 scored non-math sources.

Also report performance against A, including the previous original-prompt
screen, and the familiar revised math format. The original prompts can
request explanations that the shared answer policy rejects. Report the
native math scorer separately as a sensitivity check. No selection by
loss, response length or a post-hoc best prompt.

## Execution

The [supervisor](../../wording/launch.py) prepares a fresh private directory
under the ignored runs tree, binds the previous plan and control weights,
and requires the recorded digest and exact budget to start. It uses the
project launcher with light monitoring, mains, PowerWatch, an exclusive GPU
lease and wall and monotonic deadlines. A STOP file or interrupted phase
closes the attempt. Never run workers directly. Retain local weights,
answers, training batches and machine logs privately.
