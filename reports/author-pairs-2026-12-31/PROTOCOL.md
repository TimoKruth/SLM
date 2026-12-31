# Can the model follow a requested slot with a new distractor?

31 December 2026. A controlled test of composing practiced facts.
The [memory study](../memory-2026-12-31/REPORT.md) found that a system
could remember every subject while overlooking changes to the question.
Here each paired input has a second version with exactly the same words,
the same requested slot, and a different correct answer.

## Select and freeze before training

Use the [screened author pool](CAPACITY.md) and check its saved
counts. Shuffle with Python seed 311220 and greedily take 192 original
training records. Require disjoint groups, punctuation-normalized
questions and targets. Exclude exact target word sequences in any
selected question or rewrite. Do not select by scores or redraw.
The shared parent could have encountered these facts during prior
training. Retire the new cohort as practice material.

Use the first and last 96 as complementary halves. Within each half use
three distinct perfect matchings from the circle schedule in selected
order. Hold index zero still, rotate the rest by one per round and pair
opposite ends. Every fact has two training partners and a third partner
reserved for evaluation. Both questions use their original wording
during training. Render an instruction to answer only item A or B and
label the two questions A and B. Use both display orders and both
requests. The requested item determines the loss target. No answer
appears in the visible prompt.

## Fit

Use the [frozen causal readout](../readout-2026-12-31/PROTOCOL.md)
model, optimizer, 384 mixed updates, four frames and batch size eight.
The four frames encode the two training partners crossed with the two
target positions. Shuffle all 96 facts once per round. Each fact is
supervised 32 times, with each partner and slot equally frequent.
Use seeds 311221 and 311222. Run uniform then learned for each of halves
A and B on seed one and reverse the full order on seed two. Hold
initial weights, optimizer, tokens, targets, masks and schedule fixed
within a pair of fits. Precompute features once per half.

The instruction marker (A or B) and each of the two visible questions
are the three fields of a structured request. Tokenize each field
independently for its mean frozen input embedding. Use R as defined
in the readout protocol. Keep the final normalized hidden vector z from
the causal model on the full displayed prompt and generated prefix.
In the residual branch use x = R(R(z) + R(g1 R(q1) + g2 R(q2))).
The control sets both weights to 0.5. The treatment learns the two
weights by softmax of R(marker) times a zero-initialized 768 × 2
matrix. Supply neither target IDs nor the correct position to the gate.
Only token loss trains it. Both arms use the same readout size, plus
1,536 learned gate coefficients for the treatment. Greedy generation
retains all 16,384 vocabulary entries. No answer table or choice list.

## Evaluation and claim

For each final reloaded fit score training matching one, new matching
three and matching three with both questions rephrased using acquisition's
held-out author template. Use all four order and request combinations per
pair. Test both taught and omitted halves. Each fit generates 1,152
answers with a limit of 16 tokens, normalized exact match, one reference
and length stops counted as misses. Count correct answers, substitutions
of the other author's name and pairs with all four correct. Also report
the learned weights for each visible marker. Omitted questions measure
the effect of withholding these targets. There is no single-question
development or external comparison in this study.

Primary outcome is all four correct for each of 96 taught pairs under
new pairing and changed wording. Compare learned versus uniform by
seed with wins, losses and paired descriptive 95% intervals from
10,000 resamples within half. Report ordinary accuracy over all 384
responses per condition. A word-count-only rule cannot solve all four
because swapping displayed questions preserves its inputs but changes
the target. Require at least five additional all-correct pairs per
seed, a positive lower bound and fewer substitutions on each seed
before proposing replication. Even a positive result only shows
composition with familiar facts in this structured format. No default
adoption, broad benchmark claim or combination of seeds as new questions.

One supervised CPU attempt, at most 3,600 seconds including rests and
setup, ending by 19:25 CET. Apply the [CPU reserve rules](../binding-cpu-2026-12-31/PROTOCOL.md).
No overlap with other campaigns. No retries, extensions, GPU switch
or Qwen. Preserve all artifacts privately and publish only aggregates.
