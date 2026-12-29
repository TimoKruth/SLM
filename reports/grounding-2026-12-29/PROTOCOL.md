# Does training on competing evidence improve comprehension?

Development experiment, frozen before training. The primary comparison is
contrastive versus matched supervised training. The September parent is
the unchanged reference. Keep all endpoints separate. No adoption, retries,
extensions, test-time search, helpers or updates after looking at results.

## Training

One 1,200-second hard window including startup and verification. Fit two
97.54M FP32 continuations of the same September weights, each for exactly
1,000 updates with a fresh AdamW optimizer. Identical seed, minibatch order,
length limit 256, peak learning rate 1e-5, linear warmup for 100 updates and
gradient norm clip 1. Train only on original benchmark training partitions.
At each update use four standard replay examples with equal family mass
then equal source mass, plus one auxiliary pair of real questions about
the same passage, each with a distinct literal answer span. Target 250
passages each from SQuAD, DROP, ROPES and TyDi QA. This deliberately
increases the weight of evidence-based tasks beyond the balanced replay.
No answer substitution is ever used as a positive target.

Compute one mean cross entropy per answer, including EOS. The control
minimizes the mean of the six correct-answer losses. The contrastive arm
adds 0.25 times the logistic loss of the joint assignment margin. This
margin is the sum of the two swapped losses minus the two correct losses.
It cancels a fixed preference for one answer regardless of question.
Run the same eight rows through both arms to match compute. The control
receives no gradient from either swapped row. Use chronological endpoints.

## Evaluation

One separate 900-second hard window. One blind greedy pass per model on
a new development diagnostic drawn from Fresh47 dev groups outside the
entire standard suite. Use up to 100 distinct passages per source from
DROP, TyDi QA and Quoref. Quoref is outside the four auxiliary sources
but can occur in balanced replay. Use original prompts and references.
Also measure joint assignment by comparing length-normalized answer log
probabilities for both questions against the same two alternatives. Keep
this forced-choice diagnostic separate from generation. The alternatives
are ordered independently of the answer mapping. No keys enter generation.
A tie counts as a miss. Greedy generation gets 64 tokens for this short
span diagnostic, with cutoffs counted as misses. Normalize case and
whitespace only. Report individual answers and both-correct pairs.

Primary endpoint is exact free-answer accuracy on the paired passages.
Report paired wins and losses and a descriptive 95% bootstrap interval
resampling whole passages within sources. Check joint assignment and both
answers correct as secondary outcomes. Check breadth on all 1,021 scored
nonpilot development questions using the original 256-token protocol and
saved September baseline. Require gains on free answers and joint assignment
over both controls and no decline in breadth to recommend further validation.
No independent generalization claim. These are development groups, selected
for two distinct spans. Prior experiments may have seen related material.
Neither retired panel nor confirmation is scored or used for optimization.
