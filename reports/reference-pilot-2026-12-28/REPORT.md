# Matched development pilot · 28 December 2026

The [follow-up error analysis](DIAGNOSIS.md) examines prompt sensitivity,
repetition and grading limitations using the saved responses.

All three models answered the same 52 tasks in the same order. **Qwen 4**
finished in 5 minutes 30 seconds with no cutoffs. It answered two more
scored questions correctly than Qwen 3.8, which took 24 minutes 1 second.
That makes Qwen 4 a practical reference for short local evaluations.
Only eight questions had a correct answer from one Qwen model and a miss
from the other. That gives too little evidence for a general quality ranking.

| Model | Correct / scored | Rate | Phase time | Generated tokens | Cutoffs |
| --- | ---: | ---: | ---: | ---: | ---: |
| SLM 97.54M | 6/43 | 14.0% | 15.154 s | 2,863 | 3 |
| Qwen 3.8 27B | 23/43 | 53.5% | 1,441.328 s | 14,967 | 3 |
| Qwen 4 | 25/43 | 58.1% | 329.703 s | 8,768 | 0 |

Phase time includes input verification, model loading, generation and cleanup.
Qwen 3.8 took 4.37 times as long as Qwen 4 and generated more tokens.
Output lengths and native tokenizers affect timing, so this ratio cannot
isolate decoding speed.

## What counted

The [sampling plan](../../plans/reference-pilot-2026-12-28/README.md)
selected one development item from each of 46 sources and a second from
each of the six single-source families. HotpotQA lacks a safe direct holdout.
No confirmation items were used. The internal grader scored 43 items,
counting invalid answer formats as misses. Nine require external grading
and are excluded from every denominator. The rates weight each scored item
equally. They describe this sample only. The sample and answer protocol
differ from the September evaluations, so the rates cannot establish a
change in quality or an official benchmark score.

### Paired results on the 43 scored items

| First model | Second model | Both correct | First only | Second only | Both missed |
| --- | --- | ---: | ---: | ---: | ---: |
| SLM | Qwen 3.8 | 5 | 1 | 18 | 19 |
| SLM | Qwen 4 | 4 | 2 | 21 | 16 |
| Qwen 3.8 | Qwen 4 | 20 | 3 | 5 | 15 |

### Correct answers by family

Each model column counts correct answers out of the **scored** column.
A dash means no internal grade was available.

| Family | Tasks | Scored | SLM | Qwen 3.8 | Qwen 4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Commonsense and social | 8 | 6 | 1 | 3 | 4 |
| Dialogue | 2 | 2 | 0 | 1 | 2 |
| Entailment | 5 | 5 | 3 | 4 | 1 |
| Factual knowledge | 2 | 2 | 0 | 0 | 0 |
| Language meaning | 3 | 3 | 2 | 2 | 2 |
| Logical reasoning | 2 | 2 | 0 | 0 | 1 |
| Mathematics | 4 | 4 | 0 | 3 | 4 |
| Medical knowledge | 2 | 2 | 0 | 1 | 2 |
| Multilingual reading | 2 | 2 | 0 | 0 | 0 |
| Programming and queries | 5 | 0 | — | — | — |
| Reading and extraction | 7 | 7 | 0 | 5 | 5 |
| Science and causality | 8 | 8 | 0 | 4 | 4 |
| Summarization | 2 | 0 | — | — | — |
| **Total** | **52** | **43** | **6** | **23** | **25** |

The SLM reached its context limit on APPS (unscored), AQuA (format error)
and GSM8K (incorrect). Qwen 3.8 reached its output limit on LogiQA and
MedQA (both format errors) and PIQA (unscored). Qwen 4 ended all 52 answers
naturally. The original grades stand for all truncated answers.

## Run conditions and audit

- One pass per model ran sequentially from 22:28:24 to 22:58:12 CET.
  Total elapsed time was 1,787.938 seconds under a shared 3,600-second limit.
  Each phase received a time cap based on the remaining budget. Unused
  time stayed available to later phases. No retries, extensions, training
  or model adoption occurred.
- All profiles used greedy decoding, thinking disabled and a 240-second
  task limit. The final SLM checkpoint `checkpoint-0215720` had 420–998
  tokens left for output in its 1,024-token context.
- Ollama 0.40.21 ran the local tags `qwen3.8:27b` and
  `qwen4:35b-a3b-q4_K_M` with 16,384-token contexts and 1,024-token output
  limits. Loaded digests and context lengths matched the plans. Ollama
  identifies the latter as `qwen4exp`. The [settings guide](../../BENCHMARK_SETTINGS.md)
  explains why the tag alone is unreliable for parameter counts.
- Light monitoring completed for all phases. All 119 PowerWatch samples
  showed AC power and normal thermals. No sampling gap exceeded 45 seconds.
  Mean system CPU and GPU utilization were 24.7% and 79.7% respectively.
- The [read-only audit](../../OPERATIONS.md) verified all 156 response
  records. Task order, grades and token limits matched the saved plans.
  [Aggregate evidence](aggregate.json) includes per-source and per-family
  counts, paired outcomes, timings and hashes. The [preparation index](../../plans/reference-pilot-2026-12-28/preparation.json)
  records the suite, settings and plan digests. Prompts, answers, weights
  and system logs remain private.
