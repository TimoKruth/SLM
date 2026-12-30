# Data quality, curriculum and knowledge acquisition · 30 December 2026

Use the audited shared 97,539,072-parameter model and freeze the tied
embedding and lower eight blocks in every fit. Each new optimizer uses
AdamW, peak rate 8e-6, 100 warmup steps, cosine decay to 10% and norm
clipping at one. Use the same two independent random schedules across
recipes. Reverse the fit order for the second seed. No adoption, retries,
extension, intermediate selection or automatic follow-up. One monitored
supervised run with a 3,000-second cap and an absolute end at 21:00 CET.

## Matched interventions

Every 20 updates include ten choice, four passage, three short language
and three short TriviaQA batches in shuffled order. The endpoint is
3,200 updates per fit. Keep the 1,021 scored nonpilot development prompts
and the existing routing and grading rules. Report all fits. Score only
the final weights. Save rolling recovery snapshots at 800-step intervals.

- Raw uses eligible records from a fixed original-training reservoir after
  held group, normalized prompt and known passage exclusions. All arms
  also exclude 12-word runs from retired external question stems.
- Clean changes the data policy while matching source and padded width
  per slot with Raw. Remove repeated or conflicting normalized option sets
  for a stem, empty or punctuation-colliding options, position-dependent
  alternatives and passages with multiple aligned answer spans. Interleave
  groups and choice target indices. The comparison measures this bundle.
  These are heuristic filters. Multiple valid spans need not be defects.
- Ordered uses precisely the Clean batches, including option permutations.
  Sort the choice slots by ascending mean choice cross-entropy from the
  starting model inside each 400-update window. Leave all other slots
  unchanged. Compare with Clean.
- Repeat changes only Clean's TriviaQA batches. Replace 1,920 distinct
  questions seen once with eight shuffled passes over the same subset of
  240 questions. Keep four draws per batch and 480 batches. Compare
  development performance and recall against Clean.

## Readout

Use the final paired difference in total correct and choice correct
with 10,000 bootstrap resamples within source. Show each seed separately.
A policy warrants further study on broad development if it improves both
seeds against its matched control without losing span or choice accuracy.
Check all policies against the shared start separately. These comparisons
are exploratory and unadjusted for multiplicity.

For recall, use 96 common exposed training facts, 96 other training facts
omitted from these continuations, and the same 96 exposed questions with
a different instruction. Select from disjoint groups and distinct normalized
answers. Use greedy generation capped at 16 tokens, count truncated answers
as wrong and require exact answers after whitespace and case normalization.
Measure the shared start and every endpoint. These are training diagnostics.
The parent may already know any of these facts. Higher recall of repeated
questions is memorization evidence. Changing the instruction preserves
the question wording. Neither is evidence of new-task generalization.

No retired questions, confirmation or benchmark LLM outputs are targets.
Keep raw examples, probes, responses and model files private.
