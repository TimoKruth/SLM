# One shared model on development

**The new answer paths account for most of the improvement.** The same
97,539,072 parameters can generate text, choose a displayed answer, or
locate an answer in a passage. The last two methods improved their targeted
tasks substantially. The direct generator alone made small gains on the
broader suite and lost ground on paired passage questions.

| System | Broad correct / 1,021 | Passage correct / 448 | Both questions / 224 |
| --- | ---: | ---: | ---: |
| September, greedy | 293 | 63 | 2 |
| September, likelihood on options | 353 | — | — |
| Shared, greedy | 301 | 50 | 3 |
| Shared, routed | **434** | **145** | **23** |

The 1,021 items exclude the retired 52-item pilot. Of these, 723 have
parseable options or label sets, 141 use a supported passage format, and
157 use ordinary generation. Answer selection uses only visible prompt
content. There are no tools, retrieval calls, outside weights or supplied
answers to the passage questions. Direct and routed output share one
greedy response wherever neither head applies. The September likelihood
control comes from the [option study](ORDER-RESULTS.md).

| Route on broad development | Items | September greedy | Shared greedy | Shared routed |
| --- | ---: | ---: | ---: | ---: |
| Options and labels | 723 | 258 | 264 | 363 |
| Passage reading | 141 | 15 | 16 | 50 |
| Generation | 157 | 20 | 21 | 21 |

Relative to September generation, routing gained 217 and lost 76 items.
Ordinary shared generation gained 73 and lost 65. Length stops fell from
56 to 48 with shared generation and to 33 with routing. Factual knowledge
remained 0/30, mathematics reached only 15/124 and entailment slipped from
80 to 78 of 133. Eleven families are scored. Code, database queries and
summarization lack functional or factual graders here. See the [complete
family breakdown](joint.json) for all denominators.

## Same passage, different questions

On the separate diagnostic, routing gained 98 and lost 16 answers versus
September. The estimated difference was +18.30 percentage points, with
a descriptive 95% paired interval of +14.29 to +22.32 points. Resampling
kept both questions together and preserved source counts. The 448 questions
were chosen because a literal answer exists. These data cannot estimate
performance on arbitrary questions requiring synthesis or arithmetic.

| Subset | Questions | September | Shared greedy | Shared routed |
| --- | ---: | ---: | ---: | ---: |
| DROP | 200 | 17 | 9 | 41 |
| TyDi QA | 200 | 39 | 38 | 96 |
| Quoref | 48 | 7 | 3 | 8 |
| Both prompts and either completion fit 256 tokens | 152 | 24 | 20 | 58 |
| At least one combination exceeds 256 | 296 | 39 | 30 | 87 |

The length groups repartition the source rows. Of 23 fully correct
passages, 22 came from TyDi QA and one from DROP. Quoref remained
difficult. The exact-match criterion accepts case and whitespace variants
of a single stored reference.

## Training evidence

The [joint run](JOINT.md) reached the fixed endpoint on 30 December at
04:37 CET. All 27,000 updates completed in about 2 h 22 min including
verification. The training journal counted 34,852,940 nonpadding positions,
about 4,083 per second, across the three objectives. MLX reported 5,031 MiB
peak allocation. All 570 PowerWatch samples showed mains power and normal
temperature. Mean system GPU utilization was 98.15%. Other workloads were
present and timings are local observations.

The original matched reader experiment [stopped before saving a model](INTERRUPTION.md).
Only its frozen training examples were reused. The joint study cannot
isolate the effect of encoder depth. Before the first evaluated passage,
a synthetic serial-versus-batch check exposed a transposed-array indexing
issue in MLX. Materializing scores before indexing fixed the boundary
calculation. A separate NumPy calculation checked the training objective.

These are reused development results from one seed. They do not establish
external transfer, a performance ranking against a larger model, or a
reason to replace the default checkpoint.
