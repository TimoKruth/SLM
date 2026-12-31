# Can learned facts survive a similar distractor?

31 December 2026. Registered while the [field weighting study](../weighting-2026-12-31/PROTOCOL.md)
was running. Use its base and combined treatments regardless of
the result on authors. A question and its partner here must have
substantial word overlap and different answers. The test asks
whether the *training method* works on additional practice material.
The answers are deliberately taught during the experiment. No claim
of independence from the shared parent or general knowledge transfer.

## One original-training draw

Use TriviaQA from the Fresh47 training records only. Require original
split train and use the standard short-fact filter. Exclude all known
development and confirmation groups and prompts, retired internal
groups, prompts and recognized passage bodies, both retired external
12-word sets, earlier recall and acquisition questions and targets,
and the author cohort. Require exactly one nonempty question ending
in a question mark, no newline and at most 36 question tokens. Reject
conflicting punctuation-normalized targets for a question. Screen
every selected question and wrapper. Keep only distinct groups,
questions and answers and exclude any occurrence of a selected
answer as a complete word sequence in any selected question or wrapper.

Compute lowercase word sets on the original question, keeping runs
of at least three word characters and dropping a fixed list of
common question words. Require at least three remaining words per
question. Connect two eligible rows if they share at least two words,
one present in at most 100 eligible rows, and their set Jaccard
similarity is at least 0.4 but below one. This signals lexical
similarity only. Some pairs can share a question template or contain
different details of one subject. Never infer a common entity from
the threshold alone.

Enumerate connections sorted by corpus-row indices and shuffle with
Python seed 311260. Greedily take 96 disjoint pairs, rejecting repeated
targets, groups and questions, and excluding answer occurrences as
above. Place each pair into the corresponding held-out round-three
edge of the [circle schedule](../author-pairs-2026-12-31/PROTOCOL.md),
first 48 in A then 48 in B. For each new edge also reject a Jaccard
similarity of 0.4 or greater to an already assigned training partner
in rounds one and two. Never select by model behavior. Abort rather
than relax a threshold if the greedy draw or context checks fail.
Freeze the 192-item cohort before any fit. Retire all selected
questions and their paired forms as practice material.

## Model and endpoints

Use the same frozen shared parent, vocabulary, optimizer, scaled slot
projection, four mixed frames and 384 steps per fit. Compare the
ordinary scaled base against training-only inverse document frequency
and double question weight together. Seeds 311261 through 311266,
both halves per seed, 24 matched fits. Use base then both and halves
A then B for odd seeds. Reverse both orders for even seeds. Keep
initialization and batch order identical within each paired fit.
Use the same shared decoder and every-twelfth-batch token equality
checks including all models and alternating execution order.

Evaluate all 1,152 requests per fit. The three conditions are practiced
matching one, held-out similar matching three, and matching three
with the neutral prefix “Please answer this question. ” on **each**
field. This prefix preserves the complete original question. It tests
robustness to a wrapper, not semantic paraphrasing. Count omitted
and taught outcomes separately. Retain the 16-token greedy limit,
count clipped answers as misses, and give full pair credit only when
the correct answer appears in all four display and request orders.

Primary comparison is the third condition on taught facts, both
versus base, using paired wins, losses, and 95% intervals from
10,000 resamples of pairs within half. Report every seed, the
two-sided exact sign probability across nontied seeds, both marker
distributions, answers, cutoffs and other-answer substitutions.
Use the [same decision rule](../weighting-2026-12-31/PROTOCOL.md).
Require gains on all six seeds, median gain at least five fully
solved pairs, fewer substitutions in total and stable routing by
the combined method across both halves on at least five seeds.
No post-hoc alternative metric for advancement. The different
questions, similarity constraints and wrapper preclude attributing
differences from the author study solely to distractor similarity.

One separate supervised CPU attempt, 3,600 seconds total including
feature setup, fits, rests and evaluation. Require this time available
by the 19:25 CET cutoff. Apply the established
[reserve policy](../binding-cpu-2026-12-31/PROTOCOL.md), lease, mains,
PowerWatch, light monitoring and STOP. No campaign overlap, retries,
extensions, promotion or Qwen. Keep all private records local.
