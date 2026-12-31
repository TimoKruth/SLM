# Fewer substitutions, fewer correct answers

31 December 2026, 14:45:42–15:27:59 CET · [Protocol](PROTOCOL.md) ·
[Counts, matched contrasts and per-fit evidence](aggregate.json)

Adding loss at competing answer prefixes sharply reduced how often a
wrong answer matched another taught answer. It also **lost five and
six correct answers** on the primary mixed-batch comparisons. Neither
interval excludes zero. The change failed the rule for advancement.
Keep the original default. No result here demonstrates new knowledge
on unrelated questions.

## Recall on the 192 taught facts

Each row combines the two complementary adapters by ownership of the
fact. Original, header, wording and both count exact normalized answers
under each change. All counts success on all four forms for the same
item. The final two columns count wrong answers matching a taught
target under both changes, first for taught and then omitted questions.

| Batches | Loss | Seed | Original | Header | Wording | Both | All | Wrong taught | Wrong omitted |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Mixed | Ordinary | 1 | 31 | 25 | 21 | 19 | 16 | 104 | 127 |
| Mixed | Extra | 1 | 28 | 19 | 18 | 14 | 12 | 9 | 25 |
| Same type | Ordinary | 1 | 30 | 26 | 21 | 21 | 17 | 91 | 118 |
| Same type | Extra | 1 | 28 | 20 | 23 | 16 | 12 | 17 | 25 |
| Mixed | Ordinary | 2 | 31 | 26 | 21 | 18 | 16 | 103 | 128 |
| Mixed | Extra | 2 | 27 | 18 | 18 | 12 | 10 | 19 | 28 |
| Same type | Ordinary | 2 | 29 | 28 | 23 | 19 | 16 | 101 | 122 |
| Same type | Extra | 2 | 29 | 16 | 21 | 15 | 12 | 21 | 38 |

The unmodified parent solved one question on each form and none on
all four. Each omitted comparison scored 0/192 under both changes.
Some extra-loss adapters scored one or two on other omitted forms.
The parent and each of the 16 fits scored **0/30** on separate factual
development questions with no development length stops. On each
768-probe evaluation there were zero to four length stops, scored as
misses. Full counts by half, form, type and adapter are in the audit.

## Paired comparisons under both changes

Each cell gives wins / losses and the descriptive 95% interval in
percentage points for the first policy minus the second. The 10,000
resamples stay within fact type. The seeds share questions.

| Contrast | Seed 1 | Seed 2 |
|---|---|---|
| Extra vs ordinary, mixed | 3 / 8 [−6.25, 0.52] | 4 / 10 [−6.78, 0.52] |
| Extra vs ordinary, same type | 5 / 10 [−6.77, 1.06] | 4 / 8 [−5.73, 1.56] |
| Same type vs mixed, ordinary | 3 / 1 [−1.04, 3.13] | 2 / 1 [−1.04, 2.60] |
| Same type vs mixed, extra | 3 / 1 [−1.04, 3.13] | 5 / 2 [−1.04, 4.17] |

Grouping changed order as well as batch composition. The small
descriptive advantage for same-type grouping is inconclusive. The
extra loss may have changed what kind of mistake the model makes.
A decrease in substitutions alone does not establish better recall.

## Execution

The run completed 6,144 updates and 13,566 greedy generations.
Each fit drew 3,072 examples, including 32 exposures per taught fact.
Half A processed 100,224 tokens and 16,256 supervised targets per fit.
Half B processed 100,288 and 15,808. The 712,704 trainable parameters
were fresh for each adapter. The audit matched the schedules, token
counts and masks, and checked final weights and response journals.

Training took 1,663.5 seconds including 92.4 seconds of prefix setup.
The full CPU run took 2,536.8 seconds. Maximum recorded MLX peak during
a fit was 733.14 MiB. All 169 PowerWatch readings showed AC and normal
thermals. The battery rose from 35% to 50% without a pacing delay.
Mean system CPU and GPU readings were 43.03% and 89.09%, including
unrelated processes. The CPU worker had no exclusive use of the machine.

```sh
python3 -S -m tools.day_evidence day
.venv/bin/python -m tools.day_evidence day --replay
```
