# Where the SLM still trails Qwen

**The primary SLM solved 98 of 216 questions. Qwen 3.8 solved 155 and
Qwen 4 solved 145.** Answer selection accounted for 50 of the 57 net
additional hits for Qwen 3.8. The verifier cost extra compute and lost one
answer overall. The clearest practical benefit of the short-answer adapter
was eliminating the five length stops seen with the shared model.

## One sealed comparison

| System | Correct | Accuracy | Choices / 160 | Passages / 16 | Free response / 40 | Length stops | Median answer time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Shared FP32 baseline | 96 | 44.4% | 84 | 6 | 6 | 5 | 10.1 ms |
| Primary SLM with short-answer adapter | 98 | 45.4% | 84 | 6 | 8 | 0 | 10.3 ms |
| Short answers and gated verifier | 97 | 44.9% | 83 | 6 | 8 | 0 | 18.0 ms |
| Assisted system | 102 | 47.2% | 84 | 7 | 11 | 0 | 10.3 ms |
| Qwen 4 35B-A3B | 145 | 67.1% | 132 | 7 | 6 | 4 | 449.7 ms |
| Qwen 3.8 27B | 155 | 71.8% | 134 | 8 | 13 | 4 | 1,270.3 ms |

The primary comparison added three correct answers and lost one. The
net gain of 0.93 percentage points has a descriptive 95% paired interval
of −0.93 to +2.78 points. The primary system trailed Qwen 4 by 21.76
points (14.35 to 29.17) and Qwen 3.8 by 26.39 (18.98 to 33.80).
Intervals use 10,000 paired resamples within source. They describe the
sampled questions and do not account for training randomness, other
sources or repeated research decisions.

The gated verifier reconsidered 108 questions, encoding 420 options
individually. It switched 18 answers. Seven switches helped, eight hurt
and three left the question incorrect. The separate assisted policy
intervened eight times, with four factual retrievals, three table calculations
and one passage-year extraction. It gained four correct answers and lost
none relative to the primary system. This small exploratory gain belongs
to the combined system. No Qwen answers were used in training.

### Remaining gaps

The [paired counts](panel.json) show where the net differences come
from. Each row compares the same short-answer SLM with one reference
on the same 216 questions. A miss includes any length stop.

| Reference | Both right | Reference only | SLM only | Both missed | Net reference advantage |
|---|---:|---:|---:|---:|---:|
| Qwen 4 | 70 | 75 | 28 | 43 | 47 |
| Qwen 3.8 | 77 | 78 | 21 | 40 | 57 |

For Qwen 3.8 the route totals differ by 50 on choice, two on passages
and five on free responses. The published totals do not identify
which of the 78 reference-only wins came from each route.

On science and causality the primary system solved 12/32 versus Qwen
3.8's 26/32. On commonsense and social questions the comparison was
21/40 versus 30/40. The SLM matched Qwen 3.8 at 15/24 on language meaning.
Mathematics was 4/32 for the primary system, 6/32 with assistance and
12/32 for Qwen 3.8. Neither SLM solved any of the eight GSM8K or eight
MATH questions. Each source contributes just eight questions.

### What the timings cover

All models received the same request and a 256-token answer cap. The
SLM wrapper consumed the final-answer instruction and used the original
task text. Ollama applied the models' native chat templates with thinking
off. All used greedy decoding when generating text. Truncations counted
as misses, and no response was empty. These are local task timings with
different serving stacks. Choice and passage heads can answer without
autoregressive decoding.

The SLM policies reused identical route outputs. The primary SLM had
a median 9.3 ms to first token or complete selection. Its per-answer
times sum to 2.89 seconds versus 12.18 for the shared baseline. Assisted
timings include successful interventions and exclude unsuccessful lookups
and index construction. The combined SLM campaign took 34.5 seconds,
including checks and setup. Qwen 3.8 took 389.3 seconds and Qwen 4 took
163.5 seconds. The nonstreaming Qwen API did not expose first-token time.
PowerWatch recorded AC power and normal thermals throughout the sampled
passes. The SLM worker peaked at 1,654 MiB in MLX. No model was promoted.

## How the six phases informed this comparison

1. **Selection.** Independent answer scoring and a margin against the
   strongest wrong answer both lost ground. Neither verifier satisfied
   the two-seed qualification rule. The primary system retained the
   shared model's scorer.
2. **Data use.** Every choice fit covered 12,491 distinct groups.
   Easy-to-hard ordering and mistake replay increased hard-example
   exposure without a consistent gain. [Choice study](CHOICES.md)
3. **Math and facts.** Training used checked arithmetic steps from
   original solutions and short factual targets. Neither of the two
   generated traces that passed arithmetic checks solved its question.
4. **Depth.** The 197M continuation reached 443/1,021 on both development
   seeds versus 436 and 437 at 98M, and 423 and 409 at 352M. Only the
   98M shared backbone with its existing adapters participated in the
   sealed comparison. [Depth and cost study](DEPTH.md)
5. **Inference.** The additional verification pass increased median
   latency and did not improve accuracy. Keep it experimental.
6. **Validation.** The draw used 216 distinct groups from 27 scorable
   sources in 11 families. Eleven more scorable sources had no eligible
   groups after exclusions. All six sets of outputs were complete and
   checked before grading. The [aggregate evidence](panel.json) records
   the missing sources, every family and source score, paired comparisons,
   hashes, resource conditions and deadlines.

## Limits and decision

The [protocol](PROTOCOL.md) was fixed before training results. The
[selection evidence](candidates.json), participating weights and inference
code were frozen before the private draw. Both Qwen profiles and the SLM
plan were locked before answering. The exclusion scan covered 2,343,583
training, 87,272 development and 85,129 confirmation records. It excluded
the ordinary suites, pilot, paired passages and both earlier panels by
group, normalized question and recognized passage body. The new draw
still uses familiar sources, and related facts or wording can recur.
These are internal results. Different source coverage prevents a direct
trend comparison with the earlier 464-question panel.

**Retire these 216 groups.** Keep the September default and experimental
shared model separate. The strongest next test is a matched-time comparison
of the 98M and 197M models that trains the entire choice encoder on hard
alternatives while preserving passage reading. Use development for iteration
and obtain fresh, independently sourced questions before any adoption claim.

[Reproduce the evidence without inference](../../OPERATIONS.md#verify-the-six-phase-comparison)
