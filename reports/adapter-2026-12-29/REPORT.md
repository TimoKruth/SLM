# The assisted SLM scored 20/43 on the December pilot

The September 97.54M model with the question adapter got **18/43**.
Two calculation helpers raised the system score to **20/43 (46.5%)**.
The weights did not change. The two gains were a frequency-table total
and a polygon perimeter. Both question formats were inspected before
implementation. Treat this as a development result on familiar questions.

| Configuration | Correct / 43 | What ran |
| --- | ---: | --- |
| September SLM, direct | 6 | Full pilot instructions sent to the decoder |
| September SLM, adapted | 18 | Parse formatting instructions and rank displayed options |
| September SLM, assisted | 20 | Adapter plus structured calculation, local retrieval and year extraction |
| Qwen 3.8 | 23 | Saved direct pilot answers |
| Qwen 4 | 25 | Saved direct pilot answers |

The system received the same 52 request strings and used the unchanged
December grader. Nine tasks require external grading. Qwen references
and the 6/43 baseline come from the [audited pilot](../reference-pilot-2026-12-28/REPORT.md).
The adapter sends the underlying question to the SLM and renders the
requested answer format separately. It ranks complete visible options
by mean log probability including EOS. Free generation is capped at
256 steps within the original request's remaining context. The systems
therefore differ in decoding methods, internal prompts and budgets.
This result cannot establish equivalence to Qwen.

## What changed

The assisted system retained all 18 correct answers. It changed three
answers, fixing two and replacing one incorrect answer with another.
The training-only factual lookup failed on that third question.
Year extraction agreed with the existing correct answer. Correct
option selections accounted for 7/17. Against Qwen 4 the assisted
system got nine items right that Qwen missed and missed 14 that Qwen
got right. Against Qwen 3.8 those counts were eight and eleven.

| Other development questions | Correct / 1,021 | Relative to the single-model adapter |
| --- | ---: | --- |
| September model with adapter | 343 | Baseline |
| Same model with helpers | 354 | 12 gains and one loss |
| Two-checkpoint replay without helpers | 367 | 24 more correct in total |

Across the other 1,021 graded items, table calculation contributed a
net six, training-only retrieval five and temporal extraction zero.
No other polygon question triggered the geometry helper. The separate
[replay](ROUTING.md) used F for choices and B for all other responses.
It also scored 18/43 on the pilot. Its roles were chosen using scores
on the other development items. It does not estimate unseen performance.
[Replay counts](routing.json) include 196 additional external tasks in
the attempted count only. No confirmation questions were evaluated.

## How to interpret and reproduce the run

The [protocol](PROTOCOL.md) was fixed before inference. The worker
received prompt strings without keys or source labels, saved both
predictions, and exited before the final audit. Retrieval indexed
68,888 training questions. Temporal prefix statistics came from 33,148
multilingual training records. No remote teacher or model was used.
The calculator handles selected table operations and integral lengths
with explicit constraints. It can misread which quantity is requested.
A regression check varied dimensions, vertex labels and frequencies
on 300 synthetic calculations. This checks implementation behavior
within supported formats only.

The pilot took 7.287 seconds after a 2.561-second index build. The whole
run took 92.475 seconds including verification, within the 900-second
cap. Six PowerWatch readings showed mains power and normal thermals.
Mean system-wide GPU utilization was 89.67%. The [aggregate evidence](aggregate.json)
contains paired outcomes, source and family counts, runtime and hashes.
See [local use](../../CHAT.md#assisted-answers) and
[read-only verification](../../OPERATIONS.md#verify-the-assisted-pilot).
