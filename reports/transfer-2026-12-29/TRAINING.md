# Transfer experiment · frozen before training

Retire all 52 pilot items, including the 43 graded tasks. Never select weights,
helpers, prompts or stopping points by their scores again. The old reports
remain historical development evidence. Use the remaining development tasks
for diagnostics only. Generate the independent test after the training recipe
is frozen and keep its labels out of prediction, training and development.

One direct continuation of the September 97M endpoint with new AdamW state.
20 minutes hard total including validation, 1,000 FP32 updates, 8 independent
complete examples of at most 256 tokens per step. Draw uniformly by family,
then source, then eligible training record with replacement. Keep original
questions, rationales and answers. Use causal answer loss including EOS,
normalized separately per example. This tests whether comprehension and
reasoning on short inputs benefit from eliminating attention to unrelated
packed questions and preventing long targets from dominating the gradient.
The intervention also changes the length distribution. No attribution to a
single component. Peak learning rate 1e-5 with 100-step linear warmup, gradient
norm clip 1, seed 20261230. Only the chronological endpoint enters evaluation,
regardless of loss or development results. No retry, extension or adoption.

Use paired accuracy of the unassisted final model against the original as the
primary transfer comparison. Report the assisted original and both Qwens on
the same exam. Freeze evaluation code, scoring and budgets separately before
inference. After disclosure retire the exam from future independent claims.
