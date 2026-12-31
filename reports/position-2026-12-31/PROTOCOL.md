# Can an answer-relative position signal reduce length stops?

31 December 2026. Registered before the similar-distractor outcome.
The combined [question weighting method](../weighting-2026-12-31/REPORT.md)
increased 16-token cutoffs in the author study. As the question gains
influence, distinguishing the first token of an answer from later
tokens may become harder. Test a signal that is available at deployment
without knowing the reference answer or its length.

## Controls

Use both fixed development cohorts, first the 192 author questions
and then the 192 [lexical neighbors](../neighbors-2026-12-31/PROTOCOL.md).
No new draw. Neither set is independent. Require the previous studies
to have completed, verify cohort hashes, maintain all prior exclusions
and keep the same halves, questions, partner schedule, display orders,
markers, full-vocabulary greedy limit, masks and 384-update training
schedule. The third form changes the question opening on authors and
adds a neutral wrapper on neighbors. Analyze the cohorts separately.

Both arms start from the same frozen shared parent. Use scaled routing,
training-only inverse document frequency and double field weight as in
the combined method. The base uses its unmodified readout. For the
position arm add a fixed 768-coordinate vector to the residual input
before its last normalization. With R and q as in the earlier protocol
the new input is R(R(z) + 2 R(q) + p[t]). The output still adds
the learned residual to z. Generate p once with NumPy default_rng
seed 311270, drawing 16 × 768 independent signs uniformly from −1
and +1, stored in FP32. Every fit uses the same matrix. There are
no extra trainable values. Position t starts at zero for the first
answer token and counts generated tokens. During teacher forcing
use the compact target index. Never provide future text, a target
length, a candidate list or a stop flag to the head.

Use seeds 311271–311274 on authors and 311275–311278 on neighbors.
On odd seeds train halves A then B and within each half base then
position. Reverse both orders on even seeds. Match every pair of
fits for starting weights, steps and batches. Run each cohort's
16 final reloaded adapters on its 1,152 prompts. Use shared prompt
decoding with the same direct decoder comparison on all adapters
every twelfth batch, alternating order and requiring identical
token IDs and lengths. Reset each counter for each new batch, method
and adapter. Keep all errors and cutoffs.

## Decision

Primary endpoint per cohort and seed is the reduction in the number
of 16-token stops across all 1,152 prompts per fit, summed over its
two halves. Report separately the contributions from taught and
omitted questions. A token limit always counts as a miss. Report
changed-form fully solved taught pairs, wrong-partner responses and
raw correct answers as safeguards against generating shorter wrong
answers. Use paired 95% intervals on fully solved pairs using 10,000
resamples within half. Show the sign probability over seeds for the
cutoff endpoint within each cohort. Four seeds only allow a minimum
two-sided probability of 0.125. No pooling into a larger sample.

Consider adding positions to future study designs only if, in **each**
cohort, they strictly reduce total cutoffs on at least three seeds,
have nonnegative median differences in changed-form fully solved
pairs and correct responses, and do not increase summed wrong-partner
substitutions on that form. Never infer broader factual ability from
a change in response length. No default change.

One CPU campaign under light monitoring with a 3,300-second hard
budget including both cohorts, setup, training, scoring passes, rests
and decoder checks. Require the entire budget before 19:25 CET. Apply
the [reserve policy](../binding-cpu-2026-12-31/PROTOCOL.md), lease,
mains, PowerWatch and STOP. No overlaps, retries, extensions, GPU
switches or Qwen. Keep all individual records and weights private.
