# Mixed training reduced wrong answer reuse and also weakened recall

**Keep the September decoder.** Training on unrelated questions reduced
the rate of wrong answers matching either training pool by **26.43 percentage
points** on 256 separate development questions (paired 95% interval −32.17
to −20.31). The mixed fits lost 18 correct responses on average on 96
reserved questions and each answered just one development question correctly.
The parent answered three. This fails the retention and development criteria.

## Results across three paired seeds

Values are counts in seed order. The unmodified parent ran once. Each row
uses the same 96 answers for the first two questions and the third, reserved
question. The 256 unrelated development questions have answers outside both
training pools.

| Outcome | Parent | Control | Mixed |
| --- | ---: | --- | --- |
| First question correct / 96 | 3 | 80, 82, 81 | 53, 50, 51 |
| Second question correct / 96 | 5 | 80, 81, 80 | 51, 53, 49 |
| Reserved question correct / 96 | 4 | 36, 34, 32 | 18, 14, 16 |
| Development correct / 256 | 3 | 1, 1, 0 | 1, 1, 1 |
| Development outputs matching a repeated answer | 2 | 110, 132, 120 | 45, 43, 50 |
| Development outputs matching a background answer | 12 | 8, 3, 7 | 8, 20, 11 |
| Combined matches / 256 | 14 | 118, 135, 127 | 53, 63, 61 |
| Length stops / 544 | 1 | 1, 0, 1 | 0, 1, 0 |

All six fits received 256,551 nonpadding shifted tokens in identical paired
batches. Activating supervision on 3,072 single-use examples increased
supervised tokens from 14,912 to 31,450. Both conditions used mean
cross-entropy over active answer tokens and EOS. Consequently, the mixed
condition also reduced the relative weight of the repeated examples.
The trial cannot separate this dilution from the effect of more varied
labels. The next useful comparison would keep the contribution of the
practiced questions fixed and separately constrain changes to the parent
on unrelated questions.

## Evidence and limits

Of 72,674 candidates, 42,487 were eligible. The draw excluded earlier
panels, including the preceding natural-clue study. The 3,616 selected
groups are now retired. September may have exposed the decoder to the
training questions. The third question tests another clue for the same
answer, potentially a different fact. Only the two adapters within each
seed were paired. Uncertainty resamples the 256 questions after averaging
within-question differences over seeds. Low development hit counts and
one source limit conclusions about broad accuracy. An answer match with a
training pool does not establish how the model produced that answer.

The supervised campaign ran from 18:46:59 to 18:50:25 CET on 1 January 2027.
All 4,608 updates and 3,808 greedy responses completed in 205.53 seconds.
The 14 PowerWatch samples showed normal thermals and AC throughout.
Mean system GPU activity was 72.07%. The guard paced 10 times, reported
charge stayed at 100%, and peak MLX allocation was 1,682 MiB. No retries,
extensions, early selection or deviations. All journals were sealed before
grading. CPU replay checked all exposure counts, adapter and output hashes,
paired intervals and decision criteria.

[Plan](PROTOCOL.md) · [Preparation](preparation.json) · [Aggregate](aggregate.json)
· [Private replay code](../../tools/interleave_report.py)

Run `python3 -S -m tools.interleave_evidence` to check public counts and
decisions. Use `.venv/bin/python -m tools.interleave_report` for the
full local replay without model inference.
