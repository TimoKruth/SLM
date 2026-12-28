# Proposed training experiment

**Use the original training-style prompt as the baseline.** The
[controlled comparison](REPORT.md) found 14/43 correct with that prompt
and 7/43 with the shorter revision. Both produced repetitive math cutoffs.
Keep the current checkpoint and use the revised prompt only as a secondary
instruction-following test. This design grants no training start.

## What the training files support

The [training-only inspection](../../tools/inspect_math_targets.py) checked
the original plan hash, tokenizer and per-source training token and index
files. It counted candidates in memory. It wrote no converted examples.
The [aggregate counts](targets.json) refer to the training split only.

| Source | Training records | Original answer over 256 tokens | Short candidate | Unresolved |
| --- | ---: | ---: | ---: | ---: |
| AQuA | 92,558 | 1,284 | 63,233 | 29,325 |
| GSM8K | 7,092 | 31 | 7,016 | 76 |
| MATH | 6,969 | 1,826 | 5,317 | 1,652 |
| TabMWP | 20,655 | 0 | 20,655 | 0 |
| **Total** | **127,274** | **3,141** | **96,221** | **31,053** |

Original answer length is a separate measurement and overlaps the last
two columns. The inspection counts answer text tokens without delimiters.
All accepted candidates fit 64 answer tokens and 1,024 tokens including
the revised question, answer and stop marker. Length alone cannot establish
correctness. Only 31 GSM8K training answers exceeded 256 tokens, whereas
8 of 32 original development generations reached that limit and repeated.
That makes learned stopping behavior worth testing.

AQuA requires a single answer marker and an unambiguous option, GSM8K a
single numeric final field, MATH a single simple box without nested braces,
and TabMWP a one-line answer preserving the unit. Do not repair unresolved
keys. Before exporting any training variant, check the original records and
review a deterministic sample of each conversion, including units, signs,
percentages and option order. Retain the original examples for all sources.

## Proposed ablation

Start each arm independently from a read-only copy of checkpoint 0215720.
Use the same fresh optimizer configuration in every arm. This tests a short
fine-tuning stage. It does not resume the ended September campaign.

| Arm | Single change from the preceding arm | Question |
| --- | --- | --- |
| A | Continue the original full-sequence objective and format | Does more exposure alone help? |
| B | For a deterministic half of eligible math draws, pair a short-answer instruction with a short target and EOS | Does concise supervision reduce repeated answers? |
| C | Extend short instructions to non-math classification and option tasks with validated keys, preserving half of the original forms | Does instruction following transfer beyond math? |
| D | Double the loss weight on the single terminal EOS in transformed examples, normalizing by total weight | Does explicit stopping supervision add value? |

- Keep the 97.54M architecture, FP32, 1,024 context, tokenizer, batch size
  two and family/source sampling unchanged. Start with one paired seed,
  1,000 updates per arm and AdamW at the previous floor of 0.00003 with
  100 warmup updates. These are proposed screening settings. Confirm them
  and a hard wall budget in a separate plan before starting.
- Precompute identical source and record draws across arms. Preserve packing
  boundaries or pad shorter variants with zero loss and no attention to
  padding. Record actual tokens, transformed counts and updates per source.
  Equal update counts do not guarantee equal supervised token exposure.
- Maintain equal sequence mass across the 13 families, then across sources in
  each family. Sample before transforming. Do not let AQuA volume or ease of
  parsing change those probabilities. Keep explanations on unmodified draws.
- Use only original training examples. Recheck group and exact prompt-answer
  separation after transformation, including within-source collisions.
  Discard new collisions or overflows and fall back to the original training
  record. No pilot answers, Qwen-generated labels or held-out examples enter
  training. Preserve exclusions and all frozen artifacts.

## Evaluation and decision

Freeze the evaluation policy, a new hash-bound plan and the stopping rules
before training. Use the same full development sample and compare each arm
at its last scheduled update. Score each checkpoint on the original prompts
first and report revised prompts separately. Keep the primary prompt fixed
even if a trained variant favors another format. Report the four math sources separately,
including correct/scored, cap hits, repetition, empty or prematurely short
answers and answer length. For instruction following report valid choices,
format compliance, copied instructions and correctness separately. Include
original-format performance to detect loss of existing skills.

Treat the 43-item study as diagnostic. A read-only check of the reference
parser across 1,064 scored development records flagged two outside the
study. One ARC question uses numeric labels and one MedQA question ends
with a separate quotation mark. Resolve and test these layouts before any
full-suite use. No grade was inferred for either case. Require a gain in
math accuracy and fewer repetitive cutoffs over
the matched control. Reject a candidate that merely ends earlier or drops
the non-math macro source accuracy by more than one percentage point.
Repeat promising comparisons with independent seeds under a new budget
before selecting a recipe. The threshold is a proposed guardrail, not a
statistical guarantee.

No confirmation tuning. Keep the final chronological checkpoint as the
endpoint for a separately approved confirmation run. Report all 46 available
holdout sources, small quotas, absent HotpotQA holdout and ungraded
capabilities. Require fresh AC, PowerWatch, available resources, GPU lease,
light monitoring, STOP and fixed deadlines. No automatic retries or adoption.
