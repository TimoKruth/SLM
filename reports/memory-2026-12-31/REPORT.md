# Perfect recall hid a failure to notice a changed question

31 December 2026, 15:29:22–15:30:07 CET · [Protocol](PROTOCOL.md) ·
[Aggregate](aggregate.json)

**Word counts alone reached 192/192 on rephrased training facts.**
Adding the shared encoder features produced exactly the same primary
result, with zero wins and zero losses. Both methods also accepted
all 192 relation edits and repeated the original target every time.
Changing the requested relation while retaining the subject exposed a
failure that the rewording and omitted-question controls missed.
The combined memory failed the preregistered rule. Keep it out of the
default system.

## Assisted, closed-set recall

Each of two independent fits per policy had 96 answer classes and
384 training prompts. Combine the two complementary halves by ownership.
Each cell gives accepted correct / forced correct out of 192. All
accepted answers on these taught questions were correct.

| Head | Original | Header changed | Wording changed | Both changed |
|---|---:|---:|---:|---:|
| Words | 192 / 192 | 192 / 192 | 192 / 192 | 192 / 192 |
| Shared features | 16 / 192 | 0 / 31 | 10 / 189 | 0 / 22 |
| Combined | 192 / 192 | 192 / 192 | 192 / 192 | 192 / 192 |

On the primary contrast the observed change was 0 points [0, 0].
The shared-only head lost 192 and gained zero relative to words,
−100 points [−100, −100]. The paired bootstrap is degenerate because
every item showed the same contrast. These bounds cannot quantify
uncertainty about new wording patterns, different facts or model fits.

## Answers accepted by the rejection rule

| Head | Omitted original / header / wording / both (each of 192) | Edited relation (of 192) | Separate development A / B (each of 30) |
|---|---:|---:|---:|
| Words | 1 / 2 / 0 / 2 | 192 | 0 / 1 |
| Shared features | 0 / 0 / 0 / 0 | 6 | 0 / 0 |
| Combined | 1 / 1 / 0 / 0 | 192 | 0 / 1 |

The omitted targets cannot be returned by construction. The informative
measure there is acceptance. Every accepted relation edit reused the
original answer. Some edits may be awkward or yield the same true answer.
There are no gold answers for these edits, so this is a sensitivity
check. The development counts are coverage only. No fallback was used.

## Cost and verification

The shared CPU encoder took 10.69 seconds for both training halves and
16.50 seconds for the common 990 prompts. Fitting the six heads took
0.037 seconds and scoring their stored features took 0.039 seconds.
The full monitored attempt took 45.145 seconds. All three PowerWatch
readings were on AC with normal thermals. Charge held at 51%. The
weights and answers remain private. The audit checks training-only
centering and vocabulary, ridge optimality and agreement of all decisions
from the saved features. It does not repeat the encoder pass.

```sh
python3 -S -m tools.day_evidence memory
.venv/bin/python -m tools.day_evidence memory --replay
```
