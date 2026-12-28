# What went wrong on the 52-task development pilot?

**Check the prompt before retraining.** The same SLM checkpoint got **14/43**
with the original development prompts and **6/43** with the pilot instructions.
The difference persisted when both graders evaluated the same saved answers.
Math repetition also showed up in the larger development set with the original
prompts. It deserves separate attention.

This analysis uses existing development outputs only. The [pilot results](REPORT.md)
stand as recorded. All three models attempted 52 tasks. The same nine tasks
required external grading and remain outside the correctness analysis.

## Same checkpoint, same 43 questions

The September run used the question and answer delimiters used in
[training](../../slm/prepare.py). The December pilot kept those delimiters
and appended instructions that permit an explanation and request a marked
final line. Both runs used greedy generation from checkpoint 0215720.

| Outcome | Items |
| --- | ---: |
| Correct with both prompts | 3 |
| Correct only with the original prompt | 11 |
| Correct only with the pilot prompt | 3 |
| Missed with both prompts | 26 |

- **Grading.** Applying the pilot grader to the original 43 answers and the
  original grader to the 43 pilot answers changed zero correctness decisions.
  The two graders share scoring code, so this check cannot detect all
  weaknesses in the underlying answer keys or matching rules.
- **Length.** The original output cap was 256 tokens. The pilot allowed
  420–998 tokens depending on the prompt. Both answers ended below 256 on
  40 items, including all 14 whose grades changed. A binding output limit
  cannot account for those flips.
- **Wording.** Only 5 of the 43 answers were identical across runs. For
  comparison, 8 of 9 ungraded tasks with unchanged prompts produced identical
  answers. The ninth, APPS, hit both runs' different limits. This is a useful
  check on prompt sensitivity, although the two runs were months apart with
  different runners and budgets. A controlled comparison would isolate the
  effect of the added instructions.

## Review of all 37 SLM misses

The rows below are mutually exclusive. Cutoffs take precedence over copied
instructions. The final two columns use the original grades for the same items.

| Observed behavior | Misses | SLM correct with original prompt | Both Qwens correct in pilot |
| --- | ---: | ---: | ---: |
| Repetition at context limit | 2 | 0 | 1 |
| Copied part of the added instructions | 8 | 0 | 5 |
| Other completed answers | 27 | 11 | 10 |
| **Total** | **37** | **11** | **16** |

**Instruction copying.** Eight responses contained at least five consecutive
words from the added instructions that did not occur together in the original
question. None of the 43 scored answers used the requested final-line marker.
The grader also accepts bare answers. Removing just the literal leading
instruction sentence would recover one MedQA answer. That diagnostic was
chosen after inspection and gives no extra credit. All eight copied-instruction
items also failed under the original prompts. They cannot explain the 11 lost
answers.

**Other misses.** The 27 other responses include 11 previously correct answers
and 16 misses under both prompt styles. Manual review found wrong labels,
answers outside the offered choices and irrelevant passage fragments. At least
one LogiQA response plausibly paraphrased the keyed option. These observations
cannot establish that every remaining error needs more training. Avoid accepting
arbitrary substrings or a loosely similar option after seeing the key.

**Repetition.** AQuA and GSM8K exhausted 900 and 892 available output tokens
respectively while repeating fragments. APPS also reached the context limit,
but has no correctness grade. No pilot prompt exceeded the input context.

## What persisted on the larger development set?

The original 1,269-item development evaluation includes these same 52 items.
It provides more observations under the training prompt format, with 1,064
internally scored answers. It is an overlapping diagnostic sample.

| Original development subset | Correct / scored | Hit 256-token limit | Repetition at limit |
| --- | ---: | ---: | ---: |
| AQuA | 3/32 | 20 | 20 |
| GSM8K | 0/32 | 8 | 8 |
| MATH | 0/32 | 29 | 29 |
| TabMWP | 3/32 | 0 | 0 |
| **All mathematics** | **6/128** | **57** | **57** |
| Reading and extraction | 47/168 | 0 | 0 |
| Science and causality | 43/201 | 0 | 0 |

Repetition means a sequence of six words or numbers occurs at least five
times, allowing overlaps and ignoring punctuation and case. This heuristic
can flag legitimate repeated steps. The two longer pilot examples give little
support for increasing the output budget alone. Reading and science misses
also occurred without cutoffs. The original development set had small and
sometimes imbalanced source samples, so use source counts alongside family
totals and avoid extrapolating from a single question.

## Where the scoring rules matter

A separate check flagged these rejected answers for review. It examines the
extracted answer only. An option must map uniquely to the keyed text and any
supplied text must agree with the letter. Numeric comparisons use exact decimal
values. Listed TriviaQA aliases remain unreviewed.

| Candidate form | SLM | Qwen 3.8 | Qwen 4 |
| --- | ---: | ---: | ---: |
| Matching letter alone | 0 | 5 | 4 |
| Matching letter and option text | 0 | 2 | 1 |
| Equivalent GSM8K decimal | 0 | 1 | 0 |
| Listed TriviaQA alias | 0 | 1 | 1 |
| **Review candidates** | **0** | **9** | **6** |

Several questions display lettered options but lack structured choices for
the grader. QASC explicitly requests a letter and text while its stored
final reference contains only the text. Both Qwens followed that instruction
and were marked wrong. Other differences involve format compliance or alias
policy. The candidate counts are large relative to the two-answer gap between
the references. Their quality ordering remains uncertain.

## Recommended next experiment

1. Freeze a development-only answer policy before generating new responses.
   Validate option metadata against the displayed choices, align QASC
   instructions with its key, and report format compliance separately from
   exact correctness. Keep ambiguous aliases and paraphrases under review.
2. Run a paired SLM prompt check with the same runner, tokenizer, checkpoint,
   greedy settings and 256-token ceiling. Change only the added instructions.
   Compare correctness, copied instructions and repetition on matched items.
3. If repetition persists, test a small training change using only original
   training examples with verified short final answers and explicit stopping
   targets. Keep the family mix fixed and monitor non-math regressions.
   Keep confirmation untouched until a new endpoint is defined.

No new generation, training, scoring changes or model adoption occurred.

## Reproduce the diagnosis

On the original workstation, run the [read-only tool](../../tools/diagnose_reference_pilot.py)
from the repository root. It audits all 156 pilot responses, verifies the
development suite and checkpoint identity, and replays the original development
grades against the published per-source counts. The September journal hash was
recorded during this review. The [aggregate diagnostics](diagnosis.json)
include the hashes and counts without questions or generated text.

```sh
.venv/bin/python -m tools.diagnose_reference_pilot | cmp - reports/reference-pilot-2026-12-28/diagnosis.json
```
