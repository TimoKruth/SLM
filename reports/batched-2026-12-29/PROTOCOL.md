# End-to-end development run on the September model

Use checkpoint 0215720 without changing its weights. Regenerate the 1,269
original development answers once, using the same 256-token limit. For
393 questions with displayed options use the mean score policy from the
[ranking experiment](../selection-2026-12-29/PROTOCOL.md). Decode all
other questions in groups of up to eight, sorted within source by input
length, stopping each row at its first special token. Restore suite order
and apply the December original-prompt screen grader to both the new
answers and the hash-verified September journal. Report changes in text
and grade on the unconstrained subset. Count any divergence. Compare
option selection to both the original answers and the uniform expectation.

Measure the full pipeline including scoring, persistence and verification.
Break out the 52 December pilot identities, also graded with the December
pilot grader. These are native prompts and shorter output limits. Do not
substitute that score for the matched pilot. This is a check across
checkpoints on the same development tasks, not independent validation.

One 900-second end-to-end cap including verification and shutdown. Only
this checkpoint, one pass, no training or change to the default. Keep
light monitoring, lease, memory, power, STOP and dual deadlines. No retry,
extension or confirmation inference.
