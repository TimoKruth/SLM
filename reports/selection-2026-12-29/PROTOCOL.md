# Rank the choices displayed in the question

This development experiment tests an inference policy on the final F
checkpoint. Use the same prompts and graders as the alignment screen.
For the 14 sources with explicit labeled options, rank the complete
candidate answers by mean conditional log probability per token, including
EOS. Score all candidates for a question in a single causal batch.
Include the pilot's common final-line marker in the prefix. Use the exact
option text. Keep the displayed label for AQuA as in the training format.
QASC training targets use option text alone despite the pilot's request
for a letter. Document that mismatch. Never use keys to construct or
select candidates. Break exact ties in display order.

For every other question replay the unmodified F response. Verify all
input hashes, task identities and previous scores. Report results as a
hybrid of constrained selection and greedy generation. No extra inference
on the remaining items. Compare with the greedy F answers, the expected
number correct under uniform option choice, and a first-option control.
Show total log probability as a secondary diagnostic. Require a strict
gain over greedy on both pilot and full development, plus more correct
than expected under uniform choices on the full choice subset, to
recommend independent replication. The suites overlap. This is neither
independent validation nor a new free-generation score.

One pass only, 600 seconds including verification and cleanup. Same
light monitoring, lease, two deadlines, PowerWatch, memory, process and
mains checks as alignment. No further training, adoption or confirmation.

Within the same cap, separately measure fixed-work generation on eight
synthetic prompts of unequal lengths. Generate 32 steps even after EOS.
Compare the existing single-request cache to a masked batch of eight with
last-position projection. Warm each once, alternate order over three rounds
and report median elapsed ratio and row-wise greedy token agreement.
Any divergence precludes treating this as an interchangeable decoder.
No generated text, performance mode change or default switch is published.

Break out the same 52 pilot identities within the original-prompt pass
and the remaining 1,217 tasks. Keep the two grading policies separate.
