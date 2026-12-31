# Does training-only evidence improve selection on different subjects?

31 December 2026. A one-shot external test of an **assisted system**.
The [contextual head](../context-choice-2026-12-31/REPORT.md) did not
meet its development gate. Do not use either of those learned corrections.
Use only the original shared encoder and its previously computed raw
training logits. No earlier external responses or answers are inputs.

## External sampling frame

Use the [pinned MMLU test split](https://huggingface.co/datasets/cais/mmlu/tree/c30699e8356da336a370243923dbaf21066bb9fe)
from the earlier size comparison. Select across 12 subjects disjoint
from that comparison. Before registration a label-free schema and
capacity check at 16:15–16:16 CET gave the following ceilings after
requiring 12 stem words, four parseable choices, no recognized option
dependency, at most 384 encoded tokens and no retired external 12-word
overlap. These counts precede corpus screening and draw deduplication.

| Subject | Ceiling |
|---|---:|
| Professional psychology | 480 |
| Miscellaneous | 403 |
| Marketing | 200 |
| Nutrition | 155 |
| High school US history | 145 |
| Moral disputes | 142 |
| Human aging | 139 |
| High school world history | 131 |
| High school European history | 87 |
| World religions | 74 |
| Sociology | 73 |
| International law | 52 |

Before sampling freeze the implementation, protocol, data sources and
model. Screen stems for shared runs of 12 words with **every** Fresh47
split, earlier external stems, and other selected stems. Use the
existing renderer. Require exact agreement of the parsed choice texts
with the four source strings after whitespace normalization. Use one
private random seed to shuffle within alphabetically sorted subjects.
Take up to 100 each. Require at least 800 items from at least ten subjects.
No redraw. Seal indices, seed and prompts privately. Retire this sample
immediately. Read only question, choices and subject while constructing
the panel. No official MMLU score, full-suite coverage or semantic
independence claim.

## Fit and prediction

Use the strict [context training subset](../context-choice-2026-12-31/PROTOCOL.md)
and only records with at least four answers. Use its saved frozen
train logits after verifying all input digests. Build a lexical index
from original training records of TriviaQA, SQuAD, TyDiQA, HotpotQA,
Quoref, DROP, ROPES and SciQ. Exclude retired groups, recognized
passages, normalized prompts and earlier external 12-word overlaps.
Use original training splits only. No external records, subjects,
answers or test statistics enter fitting. Keep the index private.

Split document text into deduplicated 80-word windows with stride 60.
Use casefolded alphanumeric words of length 2–40. Keep terms in at least
two documents but at most 2% of documents. Retrieve the top 32 windows
by summed inverse document frequency of the ten rarest known distinct
stem terms. Break ties in index order. Remove stem terms from option
terms. Compute four prior features (word count, novel term count,
fraction of novel terms in the index, average inverse document frequency)
and evidence features for overlap, weighted overlap, phrase matches and
the number of supporting windows. Use the exact formulas in the pinned
implementation. Fit one shared weight per feature, with no bias or
position features. Standardize after within-question centering using
training-only scales. Minimize mean question cross-entropy plus 0.01
times squared weight norm by damped Newton steps. Require final gradient
norm below 1e-6. Store the fit, scales and decisions. No hyperparameter
search or adjustment in response to training or test performance.

- Control uses the unmodified shared FP32 mean over forward and reversed
  choice orders. Use both once per question for all arms.
- Prior adds a fitted four-feature correction to control.
- Independent uses the full fitted feature set without neural logits.
- Supported adds a fitted full-feature correction to control. This is
  the primary intervention. Bound additive corrections to ±1 logit.
  Break ties in displayed order. Each policy has its own fixed objective.

Freeze all three fits before external scoring. Never inspect partial
predictions. Verify complete predictions and the sealed draw before
reading the selected answer indices. Report all four policies per
subject and overall. Primary comparison is supported versus control.
Also compare supported versus prior to isolate the contribution of
retrieval. Give wins and losses and paired descriptive 95% intervals
from 10,000 resamples within subject. Require positive lower bounds on
both contrasts and a positive equal-subject mean change versus control
to justify replication. Preserve all results. No promotion or tuning on
these questions. Sampling variation excludes corpus and method selection.

## Resources

One supervised CPU attempt, 3,600 seconds total including index building,
training, inference and rests. Finish by 19:25 CET. Require the full
budget and the [CPU reserve rules](../binding-cpu-2026-12-31/PROTOCOL.md).
No overlap with other campaigns. No retries, extensions, GPU switch,
Qwen calls or changes to the default. Keep all private data local.
