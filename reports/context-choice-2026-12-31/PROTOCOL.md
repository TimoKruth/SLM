# Can the shared SLM use more of each option's text?

31 December 2026. A development experiment on the largest source of the
historical [gap](../gap-2026-12-30/REPORT.md). No reuse of that panel.
The [lexical combination](../lexical-2026-12-31/REPORT.md) regressed on
larger answer sets. Here the neural encoder supplies all learned signals.
No word counts, retrieval, model-generated labels or extra prompt views.

## Inputs and split

Use the audited [capped training inventory](../lexical-2026-12-31/CAPPED_PROTOCOL.md)
of 78,852 original training records. Retain the split and retirement
exclusions. From records encodable by the shared model in at most 256
tokens take up to 1,000 per source after shuffling the existing file
once with Python seed 311210. Require at least 10,000 records across
20 sources. Train on all option counts together. Evaluate the 723
previously used nonpilot development choices, without the training length
restriction. Keep their order, scorer, targets and reporting strata
fixed. Do not select, train or measure on the 298 other routes.

## Representation and fit

Run the frozen shared FP32 encoder on CPU once for the displayed order
and once for its reversal. Align both outputs to the original option
indices. The control is the mean of the two logits from its existing
linear choice head. Also report decision differences from the stored
earlier logits to identify any device effect. Use the same current
logits in all arms. Work from the final normalized hidden states, with
neither padding nor the EOS token in the option mean. For each option
construct three blocks of 768 features per order.

1. State at its end token.
2. Mean state of the option text.
3. Elementwise product of the option mean and the mean of the full
   encoded prefix, including question and answer markers.

Average each block across the two orders. Subtract the within-question
mean over valid options and rescale each resulting block to unit root
mean square with 1e-6 added inside the square root. Empty slots are
masked. Retain private features and logits to check reproduction without
further encoder inference.

Train a shared two-layer residual scorer with no biases, 2,304 inputs,
64 tanh units and one output passed through tanh. Add that correction to
the frozen control logits. Each option can change by at most one logit.
Start the first matrix from a standard normal divided by √2304 and the
second at zero. Train two fresh fits with NumPy seeds 311211 and 311212.
Use three shuffled epochs, batch size 64 including any partial final
batch, mean question cross-entropy, FP32 AdamW (0.9, 0.999), bias
correction, epsilon 1e-8, learning rate 0.001 and weight decay 0.01.
Save and reload both final fits. Never tune on intermediate performance.

## Outcomes and gate

Primary policy adds the mean correction of both fits to the control.
Also report each fit separately. Break ties in original displayed order.
Score once after all predictions are saved. Report correct, changed,
wins, losses, source counts, and 95% paired intervals from 10,000
within-source resamples for all 723 and for the 277 questions with four
or more choices. Show the complement separately. Consider the approach
promising only if the primary gains at least eight hits overall, neither
size group regresses and each individual seed improves the overall
count. This is a screen on reused data. A positive result needs separate
evaluation and is insufficient for adoption or any claim about Qwen.

## Limits

One monitored attempt, CPU only, exclusive lease, low priority, light
monitoring, single-thread math requested and the
[CPU charge safeguards](../binding-cpu-2026-12-31/PROTOCOL.md). Reserve
9,000 seconds total, including rests and setup, ending by 19:25 CET.
Require full time before launch. No parallel fit, retry, extension,
Qwen call, default change or alteration of another study. Keep caches,
responses, training records and fitted weights private.
