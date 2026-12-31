# Do specialized choice scorers transfer to new groups?

31 December 2026. A separate, prospective internal study motivated
by the [development screen](../lexical-2026-12-31/REPORT.md). The
all-question mix failed its safeguard. Do not evaluate that policy
on this panel. Test a new policy for two and three options only.
The development split suggested the scope, so a separate draw is crucial.
No change to the default model or to any route outside this scope.

## Lock before drawing

Use the audited shared 97,539,072-parameter FP32 SLM, its existing
two-order choice head and the pinned training records from the strict
reservoir. Exclude all other sizes **before** fitting. Train a separate
zero-initialized signed-hash softmax model for each size. Both use the
same text-only features as the screen, 2^20 float64 coefficients each,
two passes, AdaGrad at 0.08 with initial accumulator 0.1 and batch
size 64. Use seeds 311202 and 311203 respectively. No access to SLM
scores while fitting. Save and reload final weights. No checkpoint,
threshold or architecture selection on these questions.

- Control uses mean FP32 SLM logits over forward and reversed orders
  aligned to original option coordinates.
- Specialist uses the size-specific model alone.
- Primary adds 0.4 times each specialist logit after subtracting the
  within-question mean, clipping each **correction** to ±0.35. This
  cannot change an SLM winner with an original lead greater than 0.70.
  Break ties in displayed order. Never use source IDs to route.
- All other answer counts, reading and generation are outside the study.
  The proposed system routes them to the unchanged shared endpoint.

Freeze code, training data, recipe, baseline weights and tokenizer before
the random draw. The training algorithm is fixed before sampling. The
new scorers are fit inside the monitored run on the frozen training set.
Fit both before scoring any panel items. Inference sees prompts only.
Seal the draw seed, groups and keys privately, store the digest in the
plan and verify the draw after the worker finishes. Do not inspect
labels, grade, tune or select a model from partial output.

## Draw and analysis

Use up to 200 unique groups per source from Fresh47 development records
originally split as train. Restrict to sources represented in the two
specialist training sets. Require an unambiguous supported answer,
at most 512 encoded input tokens and a routable set of two or three
options. Exclude the training and confirmation groups, normalized prompts
and recognized passages. Exclude the original development suite, pilot,
four retired internal panels, known diagnostic prompts, recognized
12-word overlaps with the retired external stems and permutations of
specialist training examples. Retire this new draw immediately. Require
at least 800 questions and ten sources. No redrawing on quota shortfall.
These are new groups from familiar benchmarks. They are neither external
benchmarks nor proof of semantic independence.

Primary outcome is total correct, with one vote per item. Report counts
by size and source, changed answers, wins and losses and paired descriptive
95% intervals from 10,000 resamples within source. Report equal-source
average change as a sensitivity check. Count as promising only if the
primary interval lies entirely above zero, neither size regresses and
the equal-source change is positive. One seed per size, no adoption or
independent-test claim. Retain null, negative and interrupted results.

## Resources

One supervised CPU attempt, light monitoring, low priority, single-thread
math requested, original lease, memory, mains and STOP checks. Use the
[sustained CPU charge rules](../binding-cpu-2026-12-31/PROTOCOL.md)
including start at 35%, rest at 30%, stop at 25% and all thermal and
flow checks. Limit 1,800 seconds including rests. Finish by 19:25 CET.
No retries, extensions, GPU switch, Qwen call or change to the parent.
