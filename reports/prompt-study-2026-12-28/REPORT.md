# Controlled SLM prompt comparison · 28 December 2026

**Use the original training-style prompt as the baseline for this checkpoint.**
It answered 14 of the same 43 development questions correctly, compared
with six for the longer pilot instructions and seven for the shorter revision.
The revision reduced copying of instructions but recovered little accuracy.
None of the prompts solved the math repetition problem.

| Prompt | Correct / scored | Valid option / 17 | Instruction overlap | Repetition | Cutoffs | Output tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 14/43 | 9/17 | — | 2 | 2 | 773 |
| Pilot | 6/43 | 0/17 | 9 | 2 | 2 | 869 |
| Revised | 7/43 | 6/17 | 2 | 3 | 2 | 927 |

A valid option identifies a single displayed choice, which may be wrong.
Overlap counts answers that repeat three consecutive words unique to the
added text. The original prompt had no added instructions. Repetition means
a six-word sequence appeared at least five times. None of the 43 pilot
answers used the requested final-line marker. The original scoring function
gave the same total correct in each arm as the shared study policy.

## Paired outcomes

| First prompt | Second prompt | Both correct | First only | Second only | Both missed |
| --- | --- | ---: | ---: | ---: | ---: |
| Original | Pilot | 3 | 11 | 3 | 26 |
| Original | Revised | 6 | 8 | 1 | 28 |
| Pilot | Revised | 3 | 3 | 4 | 33 |

Eight items went from correct to incorrect when the original prompt was
replaced with the revision. Only one moved in the opposite direction. The
one-item lead of revised over pilot hides four gains and three losses.

Science and causality accounted for four correct original answers out of
eight, compared with zero for pilot and one for revised. All three prompts
missed all four math items. The two repetitive cutoffs in each arm occurred
on different pairs of math sources. The original hit the limit on GSM8K
and MATH, the pilot on GSM8K and AQuA, and the revision on MATH and AQuA.
The revised GSM8K answer also repeated without hitting the cap.

## Scope and evidence

This was one interleaved pass with rotating prompt order, one model load
and a fresh cache per request. The final 97.54M checkpoint, runner, greedy
decoding, 1,024-token context, 256-token generation allowance and grading
policy were held constant. All prompts fit the full output allowance.
The development sample covers 38 sources across 11 families. Nine pilot
items needing external grading were omitted. The sample informed the
revision, so reserve broader claims for an independent evaluation.

The controller ran from 23:43:11.777 to 23:43:26.666 CET, **14.889 seconds**
within the authorized 600 seconds. Light monitoring completed. Available
RAM at admission was 31.7 GiB. One PowerWatch sample fell inside the short
window, showing AC power, normal thermals, 30.2% system CPU and 78% GPU.
A single observation cannot establish average load. The GPU lease was free
after completion. There was no retry, training, Qwen inference, confirmation
access for the study or model adoption.

The [frozen design](design.json) matched the completed run. The runner
audit verified 129 unique response records and the study grader checked
the paired item identities, output limits and policy digests. Source and
family totals reconcile with the [aggregate results](aggregate.json).
The frozen tool can serialize a single observation as a Boolean in a source
or family count. True counts as one and false as zero. The file preserves
the exact report output for byte-level comparison.

See the [protocol and reproduction commands](PROTOCOL.md) and
[proposed training experiments](TRAINING_DESIGN.md). The earlier Qwen
replay used saved responses only and is separate from this SLM experiment.
