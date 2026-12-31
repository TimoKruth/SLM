# Benchmark-only SLM

Train and evaluate a small causal language model from scratch on Apple Silicon.
The research question is how much a **97.54M-parameter decoder** can learn from
47 benchmark training sources across 13 capability families. The sampler gives
each family equal sequence mass, then balances the sources within it.

The repository contains code, locked dependencies, plans and aggregate evidence.
Datasets, weights, generated answers and process logs stay on the workstation.
A clean checkout can run the synthetic CPU suite without those files.

The [experiment log](EXPERIMENTS.md) records each research question,
control, result and decision in chronological order. The
[research brief](research/README.md) connects the strongest findings,
negative results and limitations. [Registration and closeout](DEVELOPMENT.md#experiment-log)
are mandatory for all new experiments.

## Latest results

**The model learned to use some practiced facts more reliably.**
On [rephrased author questions](reports/weighting-2026-12-31/REPORT.md),
weighting distinctive question tokens and increasing the question
signal raised fully solved pairs from 2–6 to 16–21 of 96 across six
seeds. On [other training facts with similar distractors](reports/neighbors-2026-12-31/REPORT.md)
it raised that count from 4–10 to 14–19. The second test also had
more length stops and worse recall of the original practice pairings.
Neither cohort produced any correct answers on the omitted facts.
The [follow-up on length stops](reports/position-2026-12-31/REPORT.md)
reached its deadline during a battery rest with 75% of outputs saved.
It remains ungraded. The September default stays unchanged.

On [923 new questions across 12 MMLU subjects](reports/support-2026-12-31/REPORT.md),
the shared SLM scored **254/923** and adding retrieved evidence scored
**259/923**. The gain of 0.54 percentage points had a paired 95% interval
of −1.08 to +2.28. This local sample is retired. Neither this result
nor the [contextual correction](reports/context-choice-2026-12-31/REPORT.md)
on reused development questions justifies changing the default.
A [token alignment test](reports/interaction-2026-12-31/REPORT.md)
on the same 723 development choices scored 362 versus 363 for shared.

[Paired author questions](reports/author-pairs-2026-12-31/REPORT.md)
test whether the model answers the requested item when two questions
swap places. With new partners and changed wording, one training seed
solved seven of 96 pairs in all four orders and requests. The second
solved zero. [Scaling the marker scores](reports/scale-2026-12-31/REPORT.md)
made routing reliable on six of six additional seeds, versus one
with ordinary training. These questions test practiced facts. A separate
[word-based memory](reports/memory-2026-12-31/REPORT.md) retrieved
all 192 practiced answers on rephrased prompts but repeated every
old answer when the requested relation changed.
[Check the CPU studies](OPERATIONS.md#verify-the-31-december-studies).

## Earlier factual and curriculum comparisons

[Controlled factual practice](reports/acquisition-2026-12-30/REPORT.md)
tested the same 192 questions with and without training on their answers.
With both the instruction and question rephrased, spaced practice scored
**15–17/192** across two seeds and two wording conditions. Clustered
practice scored **8–14/192** with the same batches. The paired intervals
included zero in two of four comparisons. All adapters scored **0/30**
on separate factual development questions. The default stays unchanged.
[Verify the results](OPERATIONS.md#verify-factual-acquisition-and-controlled-sampling).

On [997 additional internal questions](reports/learning-2026-12-30/PANEL.md)
the selected 98M model scored **399 versus 396** for the shared start.
The paired 95% interval includes zero. It eliminated 23 length stops and
generated much shorter answers. The September default is unchanged.
The new sample is retired. No Qwen model ran on it.

- [Training data, curriculum and knowledge](reports/learning-2026-12-30/TRAINING.md)
  compares eight matched fits. Sorting batches by difficulty helped
  slightly on filtered, interleaved queues. A [two-fit follow-up](reports/learning-2026-12-30/FILTER.md)
  separated filtering from sampling. Filtering alone scored 442 and
  443/1,021, compared with 426 and 428 after interleaving. These are
  exploratory development scores.
- [Spacing and instruction variation](reports/learning-2026-12-30/RECALL.md)
  improved retention of familiar answers. The
  [second set of training facts](reports/learning-2026-12-30/CACHE.md)
  shows the tradeoff between original and changed wording. Reusing the
  frozen prefix accelerated repeated adapter training by 1.20–1.23×
  with small numerical differences.
- [Model selection](reports/learning-2026-12-30/SELECTION_RESULTS.md)
  documents the fixed choice before the new draw.
  [Check the evidence](OPERATIONS.md#diagnose-training-data-order-and-recall)
  without loading a model.

## Earlier training comparisons

In [three matched 98M experiments](reports/ablation-2026-12-30/REPORT.md),
freezing the embedding and first eight blocks preserved the most accuracy.
The frozen fits scored **429 and 434 out of 1,021** on development versus
416 and 419 for plain cross-entropy training of all layers. They used
about 29% less peak MLX memory. Neither beat the shared start at 434.
All overall difference intervals included zero. The default is unchanged.
[Verify the comparisons](OPERATIONS.md#verify-the-three-training-comparisons).

## Earlier depth comparison

The [longer 197M campaign](reports/long197-2026-12-30/REPORT.md) found
**no clear advantage from added depth** after 1,800 updates per model.
On 768 external choice questions the 197M model gained one correct answer
over the matched 98M control on one seed and lost five on the other.
On development it fell from the shared start's 434/1,021 to 407 and 402.
Training took about twice as long. The September default is unchanged.
[Verify the campaign](OPERATIONS.md#verify-the-longer-197m-campaign).

## Earlier Qwen comparison

The [six-phase comparison](reports/gap-2026-12-30/REPORT.md) evaluated
**216 new groups from 27 sources**. The shared model answered 96 correctly,
the short-answer system 98, and the separately assisted system 102.
Qwen 4 answered 145 correctly and Qwen 3.8 answered 155. The short-answer
system eliminated five length stops. Its accuracy gain remains uncertain.
Qwen 3.8 alone was correct on 78 questions and the short-answer SLM
alone on 21 in that head-to-head comparison. Multiple choice accounted
for 50 of the 57 net additional hits for Qwen 3.8.

On development, a [197M continuation](reports/gap-2026-12-30/DEPTH.md)
reached 443/1,021 on each seed. The 352M continuation lost accuracy.
Neither larger model participated in the Qwen comparison. The panel is
retired and the default remains unchanged.
[Verify the evidence](OPERATIONS.md#verify-the-six-phase-comparison).

## Earlier internal comparisons

The [overnight study](reports/overnight-2026-12-30/REPORT.md) trained one
shared model to generate answers, choose among visible options and extract
passage spans. On **464 additional question groups**, the routed SLM
scored **197/464 (42.5%)** versus **152/464 (32.8%)** for the September
SLM with option scoring. Pure generation showed no clear improvement.
Local Qwen 3.8 and Qwen 4 scored 327 and 297. The panel used familiar
sources and is now retired. These are internal research results.

On a [separate adapter check](reports/overnight-2026-12-30/ADAPTER-NOTES.md),
short-answer training raised correct responses from 58 to 69 of 496
additional generation questions. Length stops fell from 83 to zero.
Math reasoning remains weak. The 8-bit short-answer package scored
444/1,021 on ordinary development. This package was outside the Qwen
comparison. [Verify the reports](OPERATIONS.md#verify-the-overnight-reports-together).

The September checkpoint remains the default.
[Try the shared model or its private 8-bit bundle](CHAT.md#experimental-shared-model).

## Previous evidence study

In the [matched evidence study](reports/grounding-2026-12-29/REPORT.md),
the original SLM generated 63/448 exact answers. Supervised training
reached 66 and contrastive training reached 61. The original model matched
supplied answers to questions on 183/224 passages, yet generated both
answers unaided on only 2/224. Both continuations lost ground on broader
development. The September checkpoint remains the default.

## Previous independent evaluation

The [independent paired challenge](reports/transfer-2026-12-29/REPORT.md)
found **no gain from the new training run**. The original SLM scored 57/520,
the retrained checkpoint 56 and the assisted system 119. Local Qwen 3.8
scored 508 and Qwen 4 scored 499. Only 16 of 260 pairs were fully correct
with assistance, including 10 solved by table and year helpers. The September
checkpoint remains the default.

These are newly assembled synthetic short-answer tasks across all 13
families. The panel and the older pilot are retired from model selection.
[Evaluation boundaries and replay](OPERATIONS.md#transfer-study-and-evaluation-boundaries)

## Earlier development results

The [assisted September SLM](reports/adapter-2026-12-29/REPORT.md)
reached **20/43** on the December development pilot. The adapter alone
scored 18. Two correct calculations supplied the difference. The weights
are unchanged. Qwen 3.8 and Qwen 4 scored 23 and 25 on the same questions.
The pilot informed development, so these results cannot establish general
parity. [Try assisted answers locally](CHAT.md#assisted-answers).

The [batched development run](reports/batched-2026-12-29/REPORT.md)
completed 1,269 tasks in **95.6 seconds**. On the unchanged September
model, ranking displayed choices improved the score from **307 to 363
of 1,064** under the same grader. All 876 other answers matched the
saved greedy text. [Try a local batch](CHAT.md#answer-a-small-batch)
or [inspect the one-minute performance checks](OPERATIONS.md#local-cycle-checks).

[Answer-only training](reports/alignment-2026-12-29/REPORT.md) failed its
quality criteria. [Option ranking](reports/selection-2026-12-29/REPORT.md)
raised that experimental model from 5 to 10 correct on the matched
43-item pilot, still below Qwen 3.8 at 23 and Qwen 4 at 25. The
[arithmetic recognition test](reports/recognition-2026-12-29/REPORT.md)
also found little evidence for reliable calculation. These are development
results. The default weights and chat behavior are unchanged.

## Earlier experiments

The [paired arithmetic diagnostic](reports/arithmetic-2026-12-29/REPORT.md)
tested whether changing one quantity changed the answer correctly. None
of four checkpoints solved both questions in any of the 256 displayed
pairs. The two short-answer variants returned numbers for all word
problems but together answered just one correctly. The September
checkpoint remains the default.

[Protocol](reports/arithmetic-2026-12-29/PROTOCOL.md) ·
[Aggregate evidence](reports/arithmetic-2026-12-29/aggregate.json) ·
[Read-only audit](OPERATIONS.md#paired-arithmetic-diagnostic)

The [instruction wording study](reports/wording-2026-12-29/REPORT.md)
tested two new ways of asking for a short math answer. Varying the training
instructions increased the number correct under both wordings from 3 to
4 of 128. Very short wrong answers rose from 53 to 105 across 256
responses.

The [29 December training comparison](reports/screen-2026-12-29/REPORT.md)
tested four variants across the full development suite. Short instructions
helped when used consistently in training and evaluation. No variant
improved math accuracy on the original prompts while reducing repetition.
See the
[protocol](reports/screen-2026-12-29/PROTOCOL.md) for reproduction and
the [aggregate evidence](reports/screen-2026-12-29/aggregate.json) for
source and family results.

## Start with a clean checkout

Use Apple Silicon macOS with Git, Make, [uv](https://docs.astral.sh/uv/)
and Node.js 20 or newer. Run from the repository root.

```sh
make setup
make check
```

Setup installs the locked Python 3.12 environment. The checks verify package
versions, both historical plan digests and 47 frozen project files, run Ruff,
exercise the CPU pipeline on small synthetic models and test the dashboard.
The [macOS CI workflow](.github/workflows/validate.yml) runs the same commands.
No campaign, Ollama server or download of research data is required.

## Work with local artifacts

| Goal | Entry point |
| --- | --- |
| Verify the final checkpoint and tokenizer without loading MLX | `.venv/bin/python -m tools.doctor --model runs/fresh47-97m-2026-09-16` |
| Chat on CPU with the configured model | [Local chat](CHAT.md) · `.venv/bin/python -m slm.chat` |
| Inspect training history on loopback | [Training dashboard](TRAINING_DASHBOARD.md) |
| Prepare a development evaluation | [Profiles, settings and commands](BENCHMARK_SETTINGS.md) |
| Check a plan, stop a run or verify saved results | [Operations guide](OPERATIONS.md) |
| Reproduce the local validation steps | [Development](DEVELOPMENT.md) |

The [development pilot report](reports/reference-pilot-2026-12-28/REPORT.md)
compares the existing SLM with **Qwen 3.8 and Qwen 4** on the same 52 tasks
across all 13 families. The internal grader scored 43 tasks per model.

The [controlled prompt comparison](reports/prompt-study-2026-12-28/REPORT.md)
found the most correct answers with the original training-style prompts.
The [training design](reports/prompt-study-2026-12-28/TRAINING_DESIGN.md)
records the proposed interventions and decision criteria before the screen.

Qwen 3.6 stays in the historical record. On the original Mac,
[`make check-ollama`](OPERATIONS.md#ollama-executable-checks) verifies
the signed executable used for both 30 December references.
`make check-local` checks that runtime and reports the historical difference.
`make check-historical` requires the exact September executable.
Use fresh plans with matching metadata. Preparation grants no start, retry,
extension or model adoption.

## Research baseline

The original training run ended on 18 September 2026 after 215,720 updates
and 394,558,006 prediction targets. The final chronological checkpoint was
`checkpoint-0215720`. It used a new train-only tokenizer, a 1,024-token context
and no prior model or optimizer state.

The final [confirmation report](reports/fresh47-2026-09-18/REPORT.md) records
**300 correct among 1,064 scored items**. Another 203 of the 1,267 tasks lacked
a correctness grade. Only 46 sources had a safely separated direct holdout.
These internal proxies cannot establish official scores, external transfer or
general assistant quality. The [stopped Qwen comparison](reports/qwen-partial-2026-09-18/REPORT.md)
covers a partial subset under an earlier answer protocol.

[Training design](FRESH_47_TRAINING.md) · [Source coverage](BENCHMARKS_47.md) ·
[Monitoring](PERFORMANCE.md) · [PowerWatch](RESOURCE_MONITORING.md) ·
[Campaign decisions](AGENTS.md)

All pre-restart results are deprecated and retained in [verified ZIP archives](archives/README.md).
Follow the [archive policy](SICHERUNG.md). Code is licensed under
[GPL-3.0-only](LICENSE). Dataset and model redistribution rights depend on
their respective terms.
