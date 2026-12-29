# A faster development pass with the original 97.54M model

The complete run finished in **95.6 seconds**. The unchanged September
model scored **363/1,064 (34.1%)** with visible-option ranking and
batched generation, up from **307/1,064 (28.9%)** for its saved greedy
answers under the same December grader. The policy gained 62 answers
and lost six. All 876 freely generated answers matched the saved text
exactly, including the 205 items without internal grades.

| Original development prompts | Greedy | With ranking | Scored |
| --- | ---: | ---: | ---: |
| Explicit choices | 56 | 112 | 393 |
| Other graded items | 251 | 251 | 671 |
| All graded items | 307 | 363 | 1,064 |

Uniform random choice would average 105.8 correct on this set of options.
Most of the gain is consistent with enforcing a valid answer. There is
little evidence here for stronger general reasoning. The model still
scored 0/32 on factual knowledge, 5/32 on multilingual reading and
17/128 on math. The 14 additional math answers were all on AQuA.

## How to compare the numbers

- The September grader counted 315 correct. The December screen grader
  rejects three previously accepted AQuA answers and five QASC answers
  in the same journal. Both sides of the comparison above use December
  rules. The 315 control in the [training screen](../screen-2026-12-29/REPORT.md)
  is a different checkpoint after 1,000 additional steps.
- On the same 52 pilot identities, the original prompts gave 18/43
  under the pilot grader, up from 14/43. The Qwens saw extra instructions
  and different token limits. The [matched pilot](../reference-pilot-2026-12-28/REPORT.md)
  gave 6/43 for the unmodified SLM, 23 for Qwen 3.8 and 25 for Qwen 4.
  The [experimental checkpoint with ranking](../selection-2026-12-29/REPORT.md)
  got 10/43 with those instructions. None establishes parity.
- This is a second checkpoint on the same development questions. The
  46 sources cover 13 families. HotpotQA lacks a safe direct holdout.
  Confirmation remains untouched by these experiments.

## Cycle cost

Ranking took 9.847 seconds and decoding took 81.030. The loop including
scoring and persistence took 90.994 seconds. The 95.6-second total includes
launch and verification within the 900-second limit. Six PowerWatch
observations showed mains power and normal thermals. System-wide GPU
activity averaged 76.83%. There was no simultaneous serial control, so the
3.83× synthetic result should not be applied to this entire pass.

[Protocol](PROTOCOL.md) · [Aggregate results](aggregate.json) ·
[Replay](../../OPERATIONS.md#replay-the-monitored-short-experiments) ·
[Try the local batch command](../../CHAT.md#answer-a-small-batch)
