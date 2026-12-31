# What remains after excluding earlier acquisition questions?

31 December 2026, 15:40:50–15:41:10 CET. This is a feasibility check
prompted by the [word-matching shortcut](../memory-2026-12-31/REPORT.md).
No draw, fitting, model inference, holdout answer inspection or grading.

Use the original TriviaQA training records with the same five question
openings and transformations as [acquisition](../acquisition-2026-12-30/PROTOCOL.md).
Exclude earlier recall, single-pass and acquisition prompts and targets,
known development and confirmation groups and prompts, retired groups
and recognized passages, and external stem overlaps. Require the short
answer and context limits, a causal route for all variants and no
recognized exact answer in the question. Collapse punctuation and case
when checking conflicting targets and counting distinct answers.

The [private scan totals](capacity.json) give ceilings of 270 distinct
author answers, 76 years, 43 composers, 14 countries and four directors.
Only the author pool could support another 192 different answers by
itself. The field `subjects` counts distinct punctuation-normalized
question strings. No entity resolution was attempted. Separate counts
of groups, prompts and answers do not guarantee jointly feasible quotas.

```sh
.venv/bin/python -m fastcycle.fact_pool | diff - reports/author-pairs-2026-12-31/capacity.json
```
