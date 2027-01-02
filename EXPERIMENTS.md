# SLM experiment log

[Research brief and archive guide](research/README.md) · [How to add an entry](DEVELOPMENT.md#experiment-log) · [Editable register](research/experiments.json)

Read each result against its own control. The entries include diagnostics, engineering checks and plans. Several analyze the same runs, so the entry count is not a count of independent experiments.

Dates use local Central European time. A range ending earlier on the clock crosses midnight. A date alone indicates day-level evidence. Backfill means reconstructed from existing records. It makes no claim that the summary was written before the experiment.

| When | Question | Scope | Status |
| --- | --- | --- | --- |
| 2026-09-16 11:08 | [How much could a fresh decoder learn from 47 benchmark sources?](#fresh47) | confirmation | completed |
| 2026-09-18 20:38–22:49 | [Could the original scorer compare local Qwen models fairly?](#first-reference) | confirmation | partial |
| 2026-09-21 | [Could explicit answer contracts and separate reasoning profiles fit the tasks?](#response-contracts) | preparation | prepared |
| 2026-09-23 | [Can decoding overlap device work and host overhead?](#chat-pipeline) | engineering | completed |
| 2026-10-06 | [Would the revised runner preserve partial evidence and stop safely?](#runner-reliability) | preparation | prepared |
| 2026-12-28 | [Could the research environment and model inputs be verified again?](#runtime-readiness) | preparation | prepared |
| 2026-12-28 22:28–22:58 | [Where did the September SLM trail the new local references?](#reference-pilot) | pilot | completed |
| 2026-12-28 23:43:11–23:43:26 | [Did instruction length explain the loss on familiar questions?](#prompt-forms) | pilot | completed |
| 2026-12-29 00:03–01:02 | [Could shorter math supervision or stronger stopping improve accuracy?](#math-screen) | development | completed |
| 2026-12-29 20:11–20:32 | [Does instruction diversity transfer to unseen math wording?](#math-wording) | development | completed |
| 2026-12-29 21:04–21:07 | [Did a changed operand change the answer correctly?](#arithmetic-generation) | diagnostic | completed |
| 2026-12-29 21:21–21:22 | [Could the network recognize arithmetic answers it failed to generate?](#arithmetic-recognition) | diagnostic | completed |
| 2026-12-29 21:21–21:22 | [How much faster is scoring a fixed set of completions in batches?](#completion-batching) | engineering | completed |
| 2026-12-29 21:27–21:38 | [Would loss on answer tokens teach the requested output format?](#answer-loss) | development | completed |
| 2026-12-29 21:38:34–21:38:57 | [Could explicit option ranking recover misses without new weights?](#rank-options) | development | completed |
| 2026-12-29 21:41–21:42 | [Does ranking also help September weights at batch speed?](#batch-baseline) | development | completed |
| 2026-12-29 22:02–22:04 | [Could routing and deterministic helpers reach 20 of 43?](#assistance) | pilot | completed |
| 2026-12-29 22:22–22:46 | [Did the pilot improvements transfer to newly constructed pairs?](#paired-transfer) | synthetic | completed |
| 2026-12-29 22:40:28–22:40:53 | [Did the installed Qwen 4 inventory match the transfer plan?](#inventory-stop) | engineering | failed |
| 2026-12-29 23:10–23:26 | [Does contrastive supervision improve reading with competing answers?](#competing-evidence) | diagnostic | completed |
| 2026-12-29 23:37–00:16 | [Would bidirectional upper blocks suffice for a passage reader?](#reader-interruption) | training | interrupted |
| 2026-12-30 | [Could option training recover from a process scan failure?](#guarded-options) | preparation | unstarted |
| 2026-12-30 00:21–02:15 | [Does randomizing choice order remove position bias?](#option-order) | development | completed |
| 2026-12-30 02:15–04:40 | [Could one network rank, extract and generate?](#shared-backbone) | development | completed |
| 2026-12-30 04:40–05:07 | [Did routing help on additional groups from familiar sources?](#internal-replication) | internal | completed |
| 2026-12-30 05:07–05:08 | [Can batched inference reproduce all serial decisions?](#shared-batching) | engineering | completed |
| 2026-12-30 05:08–05:12 | [What did smaller weights cost in changed decisions?](#precision) | engineering | completed |
| 2026-12-30 05:12–05:24 | [Could a small adapter reduce long failed generations?](#short-adapter) | development | completed |
| 2026-12-30 05:24–05:28 | [Can grouping and releasing cache rows increase throughput?](#offline-queue) | engineering | completed |
| 2026-12-30 05:28–05:40 | [Would a reversal penalty improve option stability further?](#consistency) | development | completed |
| 2026-12-30 05:41–05:43 | [Can adapters and compressed weights be combined safely?](#deploy-adapters) | engineering | completed |
| 2026-12-30 05:43–05:46 | [Would shorter generation and consistency help on unseen groups?](#adapter-panel) | internal | completed |
| 2026-12-30 | [Can an 8-bit file serve small CPU batches faster?](#cpu-deployment) | engineering | completed |
| 2026-12-30 12:50–12:55 | [Could independent scoring or hard replay repair weak choices?](#choice-verifier) | development | completed |
| 2026-12-30 12:55–13:09 | [Would growing the shared model preserve its skills while learning?](#depth-screen) | development | completed |
| 2026-12-30 13:09–13:20 | [Which tasks accounted for the remaining gap to Qwen?](#reference-gap) | internal | completed |
| 2026-12-30 13:56–14:16 | [Did the 197M advantage survive longer training and external testing?](#long-depth) | external | completed |
| 2026-12-30 15:06–15:25 | [Could loss, learning rate or freezing explain accuracy losses?](#optimization) | development | completed |
| 2026-12-30 19:11–19:57 | [Could filtering, curriculum or repetition improve learning?](#data-curriculum) | development | completed |
| 2026-12-30 19:57–20:09 | [Do spaced practice and varied instructions improve retention?](#repetition) | recall | completed |
| 2026-12-30 20:09–20:13 | [Can averaging weights and changing option order improve selection?](#average-weights) | development | completed |
| 2026-12-30 20:14–20:26 | [Would instruction variation survive a simultaneous question rewrite?](#recall-rewrites) | recall | completed |
| 2026-12-30 20:14–20:26 | [Can repeatedly used frozen activations reduce training cost?](#training-cache) | engineering | completed |
| 2026-12-30 20:26–20:30 | [Did the selected Raw mean outperform the shared start?](#raw-panel) | internal | completed |
| 2026-12-30 20:30–20:45 | [Did filtering or interleaving account for the Clean regression?](#filter-only) | development | completed |
| 2026-12-30 20:45 | [Would the identical-batch curriculum help on Raw queues?](#raw-curriculum) | development | unstarted |
| 2026-12-30 21:50–22:01 | [Does spacing help when every training batch is identical across orders?](#acquisition) | recall | completed |
| 2026-12-30 22:33–04:30 | [Can contrast at branching answer tokens reduce confusion between taught facts?](#answer-binding) | recall | unstarted |
| 2026-12-30 22:39 | [Can disagreement and score gaps identify choice answers worth reviewing?](#choice-review) | diagnostic | completed |
| 2026-12-31 00:06–00:07 | [Do score gaps still distinguish mistakes within the same source and option count?](#choice-concordance) | diagnostic | completed |
| 2026-12-31 13:52–13:58 | [Can a small text classifier complement the shared SLM on choice questions?](#lexical-choices) | development | unstarted |
| 2026-12-31 13:59 | [How many extra examples were retained by the December training reservoir?](#reservoir-boundary) | diagnostic | completed |
| 2026-12-31 14:15:50–14:16:21 | [Does the lexical scorer complement shared predictions when the training reservoir obeys the source limit?](#capped-choices) | development | completed |
| 2026-12-31 14:21–14:22 | [Can separate binary and three-way classifiers with bounded corrections improve the shared SLM on new groups?](#specialist-panel) | internal | failed |
| 2026-12-31 14:23 | [Could any draw meet the ten-source specialist requirement?](#specialist-capacity) | diagnostic | completed |
| 2026-12-31 14:45:42–15:27:59 | [Can forcing discrimination between competing next tokens reduce wrong factual bindings on this CPU run?](#binding-cpu) | recall | completed |
| 2026-12-31 15:29:22–15:30:07 | [Can a learned answer memory improve on word matching without returning taught answers indiscriminately?](#answer-memory) | recall | completed |
| 2026-12-31 15:30:52–15:38:19 | [Does a prompt vector improve free generation when added to a trainable residual output layer?](#prompt-readout) | recall | completed |
| 2026-12-31 15:39:08–16:12:52 | [Do pooled contextual features improve the SLM's choice head while protecting larger answer sets?](#context-choice) | development | completed |
| 2026-12-31 15:40:50–15:41:10 | [Which acquisition categories still have enough distinct training answers for a new comparison?](#fact-capacity) | diagnostic | completed |
| 2026-12-31 16:13:47–16:25:03 | [Can a learned slot selector answer practiced author questions when the partner, order and wording change?](#author-pairs) | recall | completed |
| 2026-12-31 16:15–16:16 | [Can other MMLU subjects support a separate comparison without reusing the historical draw?](#support-capacity) | diagnostic | completed |
| 2026-12-31 16:26:06–16:28:48 | [Does adding lexical evidence from training documents improve the shared SLM on a new set of MMLU subjects?](#external-support) | external | completed |
| 2026-12-31 16:36:04–16:57:53 | [Does scaling learned gate logits prevent routing collapse on six new seeds?](#selector-scale) | recall | completed |
| 2026-12-31 17:00:49–17:02:20 | [Can matching option tokens to stem tokens improve choice accuracy beyond a uniform average?](#token-interaction) | development | completed |
| 2026-12-31 17:08:09–17:52:23 | [Can weighting distinctive question tokens and increasing the question signal improve paired recall?](#field-weighting) | recall | completed |
| 2026-12-31 17:54:41–18:17:47 | [Does the combined field weighting method work on other practiced facts when paired with lexically similar questions?](#similar-distractors) | recall | completed |
| 2026-12-31 18:19:51–19:14:51 | [Can a fixed relative answer position reduce cutoffs without degrading practiced recall?](#answer-position) | recall | interrupted |
| 2026-12-31 19:05 | [Can active-row packing reduce repeated CPU decoding time without changing any tokens?](#pack-continuations) | engineering | unstarted |
| 2026-12-31 19:20 | [Could length stops alone explain the loss on original pairings or the improved pair scores after changing the prompts?](#cutoff-bounds) | diagnostic | completed |
| 2026-12-31 19:41 | [How often would a future paired test detect a two-point accuracy gain?](#panel-planning) | diagnostic | completed |
| 2026-12-31 20:28:41–06:58:05 | [Can a 197M causal decoder learn the mixed task distribution from random initialization in the first overnight window?](#scratch197) | training | completed |
| 2027-01-01 08:47 | [How close were the two scratch decoders at about 52 million training tokens?](#depth-loss) | diagnostic | completed |
| 2027-01-01 09:41:54–15:37:58 | [Does continuing the scratch 197M decoder to 100 million tokens improve its fixed development answer loss?](#hundred) | training | completed |
| 2027-01-01 15:40:37–15:45:16 | [Does the 197M decoder answer more fresh four-choice questions than the 98M decoder at 100 million training tokens?](#matched) | external | completed |
| 2027-01-01 18:37:28–18:42:34 | [Can complementary natural questions and balanced answer loss improve new-clue recall on the September 98M decoder?](#clues) | recall | completed |
| 2027-01-01 18:46:59–18:50:25 | [Can unrelated training questions reduce misplaced answers while preserving recall on the 98M decoder?](#interleave) | recall | completed |
| 2027-01-01 20:50:37–22:17:39 | [Can equal GPU time improve the 98M shared ranker while a 351M model learns from scratch?](#tandem) | training | completed |
| 2027-01-02 01:27:32–02:11:13 | [Can training on the strongest rival improve 98M pooled ranking while 351M continues learning?](#rival) | training | completed |
| 2027-01-02 04:28:44–05:00:56 | [Can penalizing confident guesses from options alone improve 98M question use while 351M continues learning?](#blank) | training | completed |
| 2027-01-02 07:27:15–08:00:54 | [Can matching four questions to four shared answers improve natural choice accuracy for 98M?](#switch) | training | completed |
| 2027-01-02 08:17:06–09:46:02 | [Can matching four answers within one passage improve natural ranking as training increases?](#passage) | training | completed |
| 2027-01-02 09:54:37–10:00:36 | [Can a BF16 backbone improve synchronized throughput for both sizes without a short-run ranking collapse?](#train-precision) | engineering | completed |
| 2027-01-02 10:20:17–10:57:10 | [Can a frozen joint teacher preserve natural answer selection while 98M learns from mistakes?](#retention) | training | interrupted |
| 2027-01-02 12:19:33–12:28:08 | [Can training on the gain over answer-only logits improve full-question AQuA-RAT ranking?](#conditional) | training | interrupted |

## fresh47

**How much could a fresh decoder learn from 47 benchmark sources?**

2026-09-16 11:08 · confirmation · completed · backfill

**Method**

Train a 97,536,768-parameter decoder from scratch on 2,343,583 original training examples. Balance 13 families, then sources. After power interruptions, a user pause and an approved continuation, end training on 18 September after inspecting development. Evaluate the chronological endpoint at 215,720 updates and 394,558,006 tokens.

**Result**

Checkpoint 0215720 scored 315/1,064 on development and 300/1,064 on confirmation. Final evaluation ended 18 September at 20:27. The two suites left 205 and 203 tasks ungraded. Periodic development loss rose from a low of 1.179 to 1.191.

**Decision and limits**

Keep this checkpoint as the default. Endpoint timing was adaptive. HotpotQA lacks a safe direct holdout and 46 sources contribute evaluation tasks. No functional code or factual summary score.

[REPORT.md](reports/fresh47-2026-09-18/REPORT.md) · [aggregate.json](reports/fresh47-2026-09-18/aggregate.json) · [inference-speed.json](reports/fresh47-2026-09-18/inference-speed.json) · [plan.json](plans/fresh47-2026-09-16/plan.json) · [PREPARATION_CHECKS.json](plans/fresh47-2026-09-16/PREPARATION_CHECKS.json) · [STOP](plans/fresh47-2026-09-16/STOP) · [FRESH_47_TRAINING.md](FRESH_47_TRAINING.md) · [FRESH_47_START.md](FRESH_47_START.md) · [BENCHMARKS_47.md](BENCHMARKS_47.md)

## first-reference

**Could the original scorer compare local Qwen models fairly?**

2026-09-18 20:38–22:49 · confirmation · partial · backfill

**Method**

Start Qwen 3.6 27B on the same confirmation prompts. Compare only completed cases with saved September predictions. Qwen 3.8 was scheduled second.

**Result**

User stopped the run after 510/1,267 answers. On the 414 scored items Qwen had 40 correct and the SLM 81. Qwen hit its cap 178 times. Qwen 3.8 never started.

**Decision and limits**

Close the partial comparison. Source order biased the prefix and strict formatting rejected explanatory answers. Revise response contracts before comparing again.

[REPORT.md](reports/qwen-partial-2026-09-18/REPORT.md) · [aggregate.json](reports/qwen-partial-2026-09-18/aggregate.json) · [plan.json](plans/qwen-reference-2026-09-16/plan.json) · [PREPARATION_CHECKS.json](plans/qwen-reference-2026-09-16/PREPARATION_CHECKS.json) · [STOP](plans/qwen-reference-2026-09-16/STOP) · [QWEN_REFERENCE_COMPARISON.md](QWEN_REFERENCE_COMPARISON.md) · [QWEN_REFERENCE_START.md](QWEN_REFERENCE_START.md)

## response-contracts

**Could explicit answer contracts and separate reasoning profiles fit the tasks?**

2026-09-21 · preparation · prepared · backfill

**Method**

Prepare standard and reasoning Qwen profiles and a fixed 1,024-token SLM profile. Separate thinking from the graded answer and inspect token budgets on CPU.

**Result**

All 1,269 development tasks fit preparation. The SLM had 247–1,006 tokens available per answer. Earlier snapshots became stale after dependencies changed.

**Decision and limits**

Keep standard and reasoning results separate. No runtime, quality or long-context claim follows from admission.

[BENCHMARK_SETTINGS.md](BENCHMARK_SETTINGS.md) · [README.md](plans/evaluation-settings-2026-09-21/README.md) · [preparation.json](plans/evaluation-settings-2026-09-21/preparation.json) · [reasoning-preparation.json](plans/evaluation-settings-2026-09-21/reasoning-preparation.json)

## chat-pipeline

**Can decoding overlap device work and host overhead?**

2026-09-23 · engineering · completed · backfill

**Method**

Queue a cached forward step before reading the current token on checkpoint 0215720. Compare median throughput over three runs on eight prompts.

**Result**

The implementation commit reports GPU throughput rising from 298 to 454 tokens/s and CPU from 57.0 to 59.7 with identical outputs.

**Decision and limits**

Keep pipelining within context and stop limits. This is a small chat timing from commit b616575. The separate end-to-end September evaluation averaged 214.88 output tokens/s including overhead.

[CHAT.md](CHAT.md) · [chat.py](slm/chat.py) · [inference-speed.json](reports/fresh47-2026-09-18/inference-speed.json)

## runner-reliability

**Would the revised runner preserve partial evidence and stop safely?**

2026-10-06 · preparation · prepared · backfill

**Method**

Serialize startup with cancellation, use two clocks for deadlines and persist completed responses before advancing. Rebuild five development snapshots.

**Result**

Five profiles admitted all 1,269 tasks and passed read-only inspection. Blob hashing was deferred. Earlier September plans had stale dependencies.

**Decision and limits**

Use fresh plans with per-source counts. Mocked lifecycle checks and preparation supply no inference results.

[README.md](plans/evaluation-maintenance-2026-10-06/README.md) · [preparation.json](plans/evaluation-maintenance-2026-10-06/preparation.json)

## runtime-readiness

**Could the research environment and model inputs be verified again?**

2026-12-28 · preparation · prepared · backfill

**Method**

Rebuild five version 2 plans at runner revision 4fb2354, validate checkpoint structure and hash the ten distinct local Ollama blobs.

**Result**

All 1,269 tasks fit each profile. Historical hashes matched for 337/337 SLM inputs and 50/51 Qwen inputs. The installed Ollama executable changed.

**Decision and limits**

Preserve the historical mismatch. Use fresh metadata for new runs. No new scores or inference.

[README.md](plans/evaluation-readiness-2026-12-28/README.md) · [preparation.json](plans/evaluation-readiness-2026-12-28/preparation.json)

## reference-pilot

**Where did the September SLM trail the new local references?**

2026-12-28 22:28–22:58 · pilot · completed · backfill

**Method**

Run the same 52 development items across 13 families once per model. Compare 43 internally scored answers and leave nine ungraded.

**Result**

SLM 6/43, Qwen 3.8 23/43 and Qwen 4 25/43. Phase times were 15.2, 1,441.3 and 329.7 seconds. Replaying the original SLM prompts suggested an eight-answer formatting penalty.

**Decision and limits**

Test prompt sensitivity before training. Only eight scored items distinguished the Qwens. Different native limits and generation lengths complicate timing.

[REPORT.md](reports/reference-pilot-2026-12-28/REPORT.md) · [aggregate.json](reports/reference-pilot-2026-12-28/aggregate.json) · [DIAGNOSIS.md](reports/reference-pilot-2026-12-28/DIAGNOSIS.md) · [diagnosis.json](reports/reference-pilot-2026-12-28/diagnosis.json) · [README.md](plans/reference-pilot-2026-12-28/README.md) · [preparation.json](plans/reference-pilot-2026-12-28/preparation.json)

## prompt-forms

**Did instruction length explain the loss on familiar questions?**

2026-12-28 23:43:11–23:43:26 · pilot · completed · backfill

**Method**

Hold checkpoint, 43 questions, scoring and greedy decoding fixed. Generate 129 answers across original, pilot and shorter revised prompts.

**Result**

Original scored 14/43, pilot 6/43 and revision 7/43. Valid choices were 9, 0 and 6 of 17. Repetition persisted.

**Decision and limits**

Use the original prompt for this baseline. Design training controls for math targets, instructions and termination. Reused pilot items cannot confirm transfer.

[PROTOCOL.md](reports/prompt-study-2026-12-28/PROTOCOL.md) · [REPORT.md](reports/prompt-study-2026-12-28/REPORT.md) · [aggregate.json](reports/prompt-study-2026-12-28/aggregate.json) · [design.json](reports/prompt-study-2026-12-28/design.json) · [replay.json](reports/prompt-study-2026-12-28/replay.json) · [targets.json](reports/prompt-study-2026-12-28/targets.json) · [TRAINING_DESIGN.md](reports/prompt-study-2026-12-28/TRAINING_DESIGN.md)

## math-screen

**Could shorter math supervision or stronger stopping improve accuracy?**

2026-12-29 00:03–01:02 · development · completed · backfill

**Method**

Continue September weights for 1,000 updates per arm. Compare ordinary continuation A, short math prompts and targets B, added short choice instructions C and double terminal weight D on original and revised prompts.

**Result**

Original prompts scored 315, 326, 315 and 315 of 1,064. All scored 3/128 math. Repetitive math cutoffs rose from 58 to 60, 63 and 63. With revised prompts math hits were 3, 8, 11 and 10 of 128. C and D had identical inputs.

**Decision and limits**

No arm met the joint criteria. The higher total for B did not solve math. Check robustness under new wordings.

[PROTOCOL.md](reports/screen-2026-12-29/PROTOCOL.md) · [REPORT.md](reports/screen-2026-12-29/REPORT.md) · [aggregate.json](reports/screen-2026-12-29/aggregate.json) · [preparation.json](reports/screen-2026-12-29/preparation.json)

## math-wording

**Does instruction diversity transfer to unseen math wording?**

2026-12-29 20:11–20:32 · development · completed · backfill

**Method**

Compare E trained with four instructions against the saved A and B controls. Require success on each problem under both new wordings.

**Result**

A, B and E solved 1, 3 and 4 of 128 under both. Very short wrong answers increased from 53 to 105 of 256 for E versus B.

**Decision and limits**

Decline replication. Separate the ability to emit a number from the ability to calculate it.

[PROTOCOL.md](reports/wording-2026-12-29/PROTOCOL.md) · [REPORT.md](reports/wording-2026-12-29/REPORT.md) · [aggregate.json](reports/wording-2026-12-29/aggregate.json) · [preparation.json](reports/wording-2026-12-29/preparation.json)

## arithmetic-generation

**Did a changed operand change the answer correctly?**

2026-12-29 21:04–21:07 · diagnostic · completed · backfill

**Method**

Present 128 underlying pairs as equations and word problems across four operations. Score both members together for September, A, B and E.

**Result**

All four checkpoints solved 0/256 displayed pairs. They scored 0, 0, 3 and 2 of 512 individual questions. B and E returned numbers on all word problems but got just one right between them.

**Decision and limits**

Check recognition separately. The two formats reuse the same underlying problems.

[PROTOCOL.md](reports/arithmetic-2026-12-29/PROTOCOL.md) · [REPORT.md](reports/arithmetic-2026-12-29/REPORT.md) · [aggregate.json](reports/arithmetic-2026-12-29/aggregate.json) · [operands.json](reports/arithmetic-2026-12-29/operands.json) · [preparation.json](reports/arithmetic-2026-12-29/preparation.json)

## arithmetic-recognition

**Could the network recognize arithmetic answers it failed to generate?**

2026-12-29 21:21–21:22 · diagnostic · completed · backfill

**Method**

Rank four supplied completions per item, compare scores without the question and subtract answer priors. Candidate construction used the correct answer.

**Result**

September solved 11/256 pairs versus 14 without the question and 16 expected by chance. B and E both solved 6 and picked operands on 404 and 400 of 512 items.

**Decision and limits**

No reliable calculation signal. Supplied choices make this a diagnostic only.

[PROTOCOL.md](reports/recognition-2026-12-29/PROTOCOL.md) · [REPORT.md](reports/recognition-2026-12-29/REPORT.md) · [aggregate.json](reports/recognition-2026-12-29/aggregate.json) · [preparation.json](reports/recognition-2026-12-29/preparation.json)

## completion-batching

**How much faster is scoring a fixed set of completions in batches?**

2026-12-29 21:21–21:22 · engineering · completed · backfill

**Method**

Within the arithmetic recognition run, time September scoring of the same 64 completions individually and in groups of eight and 32.

**Result**

Median times were 370.3, 118.8 and 103.6 ms. The largest batch was 3.57 times as fast as individual scoring.

**Decision and limits**

Test batching on end-to-end workloads. This timing covers fixed candidate scoring only.

[PROTOCOL.md](reports/recognition-2026-12-29/PROTOCOL.md) · [REPORT.md](reports/recognition-2026-12-29/REPORT.md) · [aggregate.json](reports/recognition-2026-12-29/aggregate.json)

## answer-loss

**Would loss on answer tokens teach the requested output format?**

2026-12-29 21:27–21:38 · development · completed · backfill

**Method**

Train F for 1,000 updates on the math screen control draws, masking prompt loss and reformatting eligible targets. Compare with September on pilot prompts and full original development. Both masking and formatting changed.

**Result**

F produced the requested marker on all 43 graded pilot tasks but scored 5/43 versus 6/43. It scored 312/1,064 on development and answered just 1/17 pilot choices correctly.

**Decision and limits**

Reject F as a replacement. Test explicit ranking of displayed candidates.

[PROTOCOL.md](reports/alignment-2026-12-29/PROTOCOL.md) · [REPORT.md](reports/alignment-2026-12-29/REPORT.md) · [aggregate.json](reports/alignment-2026-12-29/aggregate.json) · [preparation.json](reports/alignment-2026-12-29/preparation.json)

## rank-options

**Could explicit option ranking recover misses without new weights?**

2026-12-29 21:38:34–21:38:57 · development · completed · backfill

**Method**

Compare F greedy decoding with likelihood ranking on displayed choices. Reuse every non-choice output.

**Result**

Pilot accuracy rose from 5 to 10 of 43. Development rose from 312 to 378 of 1,064, driven by 58 to 124 of 393 choices.

**Decision and limits**

The screen passed. Check another checkpoint and distinguish valid output from reasoning.

[PROTOCOL.md](reports/selection-2026-12-29/PROTOCOL.md) · [REPORT.md](reports/selection-2026-12-29/REPORT.md) · [aggregate.json](reports/selection-2026-12-29/aggregate.json) · [preparation.json](reports/selection-2026-12-29/preparation.json)

## batch-baseline

**Does ranking also help September weights at batch speed?**

2026-12-29 21:41–21:42 · development · completed · backfill

**Method**

Batch 1,269 original questions, score explicit options and compare against saved greedy answers under the December grader.

**Result**

307 to 363 of 1,064 in 95.6 seconds, with 62 wins and six losses. All 876 free generations matched. Ranked choices scored 112/393 against a uniform expectation of 105.8.

**Decision and limits**

Keep ranking optional. The December grader rejected eight answers counted in September’s 315, so use 307 for this comparison.

[PROTOCOL.md](reports/batched-2026-12-29/PROTOCOL.md) · [REPORT.md](reports/batched-2026-12-29/REPORT.md) · [aggregate.json](reports/batched-2026-12-29/aggregate.json) · [preparation.json](reports/batched-2026-12-29/preparation.json)

## assistance

**Could routing and deterministic helpers reach 20 of 43?**

2026-12-29 22:02–22:04 · pilot · completed · backfill

**Method**

Parse the request, rank visible options and render answers separately. Add structured calculation, retrieval and year extraction. Also replay F on choices and B elsewhere.

**Result**

Direct, adapted and assisted September scored 6, 18 and 20 of 43. Two inspected calculation formats supplied the last two hits. The F/B replay scored 18. Outside the pilot, adaptation, assistance and replay scored 343, 354 and 367 of 1,021.

**Decision and limits**

Report the 20 as assisted development performance. Retire the entire pilot and test transfer independently.

[PROTOCOL.md](reports/adapter-2026-12-29/PROTOCOL.md) · [REPORT.md](reports/adapter-2026-12-29/REPORT.md) · [aggregate.json](reports/adapter-2026-12-29/aggregate.json) · [preparation.json](reports/adapter-2026-12-29/preparation.json) · [ROUTING.md](reports/adapter-2026-12-29/ROUTING.md) · [routing.json](reports/adapter-2026-12-29/routing.json) · [study_adapter.py](fastcycle/study_adapter.py)

## paired-transfer

**Did the pilot improvements transfer to newly constructed pairs?**

2026-12-29 22:22–22:46 · synthetic · completed · backfill

**Method**

Train for 1,000 updates with eight complete short examples per step and per-example answer loss. Lock an exam with 20 pairs per family. Compare five systems and require both answers for pair credit.

**Result**

September scored 57/520, retrained 56, assisted 119, Qwen 3.8 508 and Qwen 4 499. Retraining gained 14 and lost 15. Assistance solved 16/260 full pairs, ten via helpers. One Qwen 4 metadata check closed before any request. A corrected inventory allowed one real pass within the original deadline.

**Decision and limits**

Retire the 520 questions. Reject the new endpoint. Valid choice formatting and helpers explain much of the apparent gain. Test whether the model can locate evidence.

[TRAINING.md](reports/transfer-2026-12-29/TRAINING.md) · [PROTOCOL.md](reports/transfer-2026-12-29/PROTOCOL.md) · [REPORT.md](reports/transfer-2026-12-29/REPORT.md) · [INVENTORY.md](reports/transfer-2026-12-29/INVENTORY.md) · [aggregate.json](reports/transfer-2026-12-29/aggregate.json) · [lineage.json](reports/transfer-2026-12-29/lineage.json) · [study_transfer.py](fastcycle/study_transfer.py) · [study_exam.py](fastcycle/study_exam.py)

## inventory-stop

**Did the installed Qwen 4 inventory match the transfer plan?**

2026-12-29 22:40:28–22:40:53 · engineering · failed · backfill

**Method**

During paired-transfer, verify metadata against the frozen model configuration before allowing the first question.

**Result**

The installed set of supported thinking modes differed. Admission stopped with zero chat requests, zero predictions and no score.

**Decision and limits**

Preserve the stopped attempt. A separate corrected snapshot retained the original deadline and model digests. Only that snapshot served the Qwen 4 pass reported above.

[INVENTORY.md](reports/transfer-2026-12-29/INVENTORY.md) · [aggregate.json](reports/transfer-2026-12-29/aggregate.json)

## competing-evidence

**Does contrastive supervision improve reading with competing answers?**

2026-12-29 23:10–23:26 · diagnostic · completed · backfill

**Method**

Compare September, supervised and contrastive continuations on two questions for each of 224 passages. Separately assign two supplied answers to their questions.

**Result**

Free generation scored 63, 66 and 61 of 448. September assigned 183/224 pairs correctly but generated both answers on only 2/224. Broader development fell from 293 to 283 and 286 of 1,021.

**Decision and limits**

Neither continuation qualifies. Matching supplied answers is much easier. Test extractive span prediction without candidates.

[PROTOCOL.md](reports/grounding-2026-12-29/PROTOCOL.md) · [REPORT.md](reports/grounding-2026-12-29/REPORT.md) · [aggregate.json](reports/grounding-2026-12-29/aggregate.json) · [diagnostic.json](reports/grounding-2026-12-29/diagnostic.json) · [study_grounding.py](fastcycle/study_grounding.py) · [study_grounding_eval.py](fastcycle/study_grounding_eval.py)

## reader-interruption

**Would bidirectional upper blocks suffice for a passage reader?**

2026-12-29 23:37–00:16 · training · interrupted · backfill

**Method**

Plan two 9,000-step readers with four versus twelve bidirectional layers. Train on token-aligned literal answers, allowing multiple occurrences.

**Result**

On 30 December the competing-job process scan failed on macOS at step 8,525 of the first arm. No endpoint was saved. The second arm never started.

**Decision and limits**

No quality estimate. Later runs use rolling recovery snapshots and one rescan for this specific process-list race. Reuse prepared batches only.

[READER.md](reports/overnight-2026-12-30/READER.md) · [INTERRUPTION.md](reports/overnight-2026-12-30/INTERRUPTION.md) · [study_reader.py](fastcycle/study_reader.py) · [study_reader_eval.py](fastcycle/study_reader_eval.py)

## guarded-options

**Could option training recover from a process scan failure?**

2026-12-30 · preparation · unstarted · backfill

**Method**

Replace the unused preparation with an otherwise matched plan that saves optimizer and model state every 1,000 updates and rescans once on the observed process race.

**Result**

Original preparation was stopped before training. The subsequent guarded campaign completed and recorded a successful rescan.

**Decision and limits**

Preserve the unused plan separately. No automatic retry of interrupted model work.

[OPTIONS.md](reports/overnight-2026-12-30/OPTIONS.md) · [ORDER-RESULTS.md](reports/overnight-2026-12-30/ORDER-RESULTS.md)

## option-order

**Does randomizing choice order remove position bias?**

2026-12-30 00:21–02:15 · development · completed · backfill

**Method**

Train ordered and shuffled specialists for 12,000 updates each on matched records. Average forward and reversed logits for 723 supported items. Keep the other 298 outputs fixed.

**Result**

Ordered and shuffled scored 364 and 366 of 1,021 versus 353 for September likelihood. Reversals dropped from 413 to 137 of 723. Two extra hits concealed 129 gains and 127 losses.

**Decision and limits**

Use shuffling for stability. One seed and strong task differences limit accuracy claims. Preserve the two-order comparison.

[OPTIONS.md](reports/overnight-2026-12-30/OPTIONS.md) · [ORDER-RESULTS.md](reports/overnight-2026-12-30/ORDER-RESULTS.md) · [options.json](reports/overnight-2026-12-30/options.json) · [study_options.py](fastcycle/study_options.py) · [study_options_eval.py](fastcycle/study_options_eval.py)

## shared-backbone

**Could one network rank, extract and generate?**

2026-12-30 02:15–04:40 · development · completed · backfill

**Method**

Add 2,304 head parameters to September, use bidirectional upper layers for two tasks and retain causal replay. Train 27,000 updates. Compare routed and purely causal outputs.

**Result**

September greedy, shared greedy and shared routed scored 293, 301 and 434 of 1,021. On 448 passage questions they scored 63, 50 and 145. September likelihood scored 353/1,021.

**Decision and limits**

Use this 97,539,072-parameter model as the shared experimental control. Check routing on unused groups before attributing gains to generation.

[JOINT.md](reports/overnight-2026-12-30/JOINT.md) · [DEVELOPMENT.md](reports/overnight-2026-12-30/DEVELOPMENT.md) · [joint.json](reports/overnight-2026-12-30/joint.json) · [study_joint.py](fastcycle/study_joint.py) · [study_joint_eval.py](fastcycle/study_joint_eval.py)

## internal-replication

**Did routing help on additional groups from familiar sources?**

2026-12-30 04:40–05:07 · internal · completed · backfill

**Method**

Freeze six systems and score once on 464 groups from 30 sources after all passes finished. Compare against both likelihood and greedy September controls.

**Result**

Routed shared scored 197/464 versus 152 with September likelihood, 97 wins and 52 losses. Gain +9.70 percentage points, paired 95% interval +4.74 to +14.44. Greedy shared scored 125 versus 128. Qwen 3.8 scored 327 and Qwen 4 scored 297.

**Decision and limits**

Retire this panel. Evidence supports routed performance within this pool. Greedy generation did not improve clearly and the shared model had one training seed.

[REPLICATION.md](reports/overnight-2026-12-30/REPLICATION.md) · [REPORT.md](reports/overnight-2026-12-30/REPORT.md) · [replication.json](reports/overnight-2026-12-30/replication.json) · [study_replication.py](fastcycle/study_replication.py)

## shared-batching

**Can batched inference reproduce all serial decisions?**

2026-12-30 05:07–05:08 · engineering · completed · backfill

**Method**

Compare shared FP32 batches with saved serial answers, route, token count and stop behavior on development and passages.

**Result**

All 1,469 outputs matched. Broad time fell from 54.09 to 33.23 seconds. Passage time increased from 7.20 to 9.13 seconds.

**Decision and limits**

Offer batching and measure each workload separately. Serial and batched timings came from different runs.

[REPORT.md](reports/overnight-2026-12-30/REPORT.md) · [speed.json](reports/overnight-2026-12-30/speed.json) · [study_joint_speed.py](fastcycle/study_joint_speed.py)

## precision

**What did smaller weights cost in changed decisions?**

2026-12-30 05:08–05:12 · engineering · completed · backfill

**Method**

Convert the shared FP32 model to mixed FP16, 8-bit and 4-bit representations. Evaluate the same 1,021 broad and 448 passage questions in batches.

**Result**

File sizes were 390.17, 220.30, 109.81 and 61.06 MB. Broad hits were 434, 434, 438 and 430. Converted outputs or stops changed on 3, 28 and 282 of 1,469.

**Decision and limits**

Keep 8-bit optional for storage. Small development differences and single timings cannot establish superiority. Converted models were outside the locked comparison.

[COMPACT.md](reports/overnight-2026-12-30/COMPACT.md) · [REPORT.md](reports/overnight-2026-12-30/REPORT.md) · [compact.json](reports/overnight-2026-12-30/compact.json) · [study_compact.py](fastcycle/study_compact.py)

## short-adapter

**Could a small adapter reduce long failed generations?**

2026-12-30 05:12–05:24 · development · completed · backfill

**Method**

Train 712,704 rank-16 adapter parameters for 4,800 updates. Route only the 157 generative questions through it. Reassign responses within source after scoring to diagnose shortcuts.

**Result**

Generation rose from 21 to 27 of 157, overall from 434 to 440 of 1,021. Length stops fell from 33 to zero. Generated tokens fell from 11,125 to 302. A single answer recurred on 13/31 MATH items.

**Decision and limits**

Test on fresh groups. The exploratory reassignment check cannot demonstrate math reasoning.

[FALLBACK.md](reports/overnight-2026-12-30/FALLBACK.md) · [REPORT.md](reports/overnight-2026-12-30/REPORT.md) · [fallback.json](reports/overnight-2026-12-30/fallback.json) · [answer-alignment.json](reports/overnight-2026-12-30/answer-alignment.json) · [study_fallback.py](fastcycle/study_fallback.py)

## offline-queue

**Can grouping and releasing cache rows increase throughput?**

2026-12-30 05:24–05:28 · engineering · completed · backfill

**Method**

Compare groups of eight, method and length grouping within 128 requests, and grouping plus removal of completed cache rows. Reverse schedule order on the second pass.

**Result**

All 8,814 outputs matched. Broad throughput was 31.37, 30.65 and 39.10 items/s. Passage throughput was 58.18, 88.44 and 86.93 items/s.

**Decision and limits**

Offer the combined schedule offline. Grouping alone slowed the broad mix slightly. Waiting for a queue adds latency.

[PACKED.md](reports/overnight-2026-12-30/PACKED.md) · [REPORT.md](reports/overnight-2026-12-30/REPORT.md) · [packed.json](reports/overnight-2026-12-30/packed.json) · [study_packed.py](fastcycle/study_packed.py)

## consistency

**Would a reversal penalty improve option stability further?**

2026-12-30 05:28–05:40 · development · completed · backfill

**Method**

Train an adapter for 4,800 updates on shuffled choices and their reversed views with a consistency penalty. Compare with the shared scorer.

**Result**

Correct choices fell from 363 to 356 of 723 with 18 wins and 25 losses. Reversal disagreements rose from 136 to 143. Overall accuracy fell to 427/1,021.

**Decision and limits**

Keep as a negative control. Neither planned endpoint improved.

[CONSISTENCY.md](reports/overnight-2026-12-30/CONSISTENCY.md) · [REPORT.md](reports/overnight-2026-12-30/REPORT.md) · [consistency.json](reports/overnight-2026-12-30/consistency.json) · [study_consistency.py](fastcycle/study_consistency.py)

## deploy-adapters

**Can adapters and compressed weights be combined safely?**

2026-12-30 05:41–05:43 · engineering · completed · backfill

**Method**

Reload FP32 and 8-bit packages with the short adapter alone or both adapters. Compare integrated calls to separate serial paths.

**Result**

Short alone scored 440 and 444 of 1,021 for FP32 and 8-bit. Both adapters scored 433 and 434. Every representation scored 145/448 on passages. Both FP32 paths reproduced separate serial outputs.

**Decision and limits**

Keep packages opt-in. The 8-bit short configuration changed 19 broad outputs versus FP32 short. Check empty answers explicitly.

[COMPOSITION.md](reports/overnight-2026-12-30/COMPOSITION.md) · [REPORT.md](reports/overnight-2026-12-30/REPORT.md) · [composition.json](reports/overnight-2026-12-30/composition.json) · [study_composition.py](fastcycle/study_composition.py)

## adapter-panel

**Would shorter generation and consistency help on unseen groups?**

2026-12-30 05:43–05:46 · internal · completed · backfill

**Method**

Compare five locked systems on 816 additional groups, split into 496 generative and 320 choice tasks.

**Result**

FP32 short improved from 58 to 69 of 496 with 15 wins and four losses. Paired gain +2.22 points, 95% interval +0.61 to +4.03. Length stops fell from 83 to zero. Adding consistency raised option hits from 146 to 149 of 320.

**Decision and limits**

Retire the sample. Short answers helped this targeted mix. Math and option effects remain uncertain. These questions differ from the 464-group comparison.

[LOCKED_ADAPTERS.md](reports/overnight-2026-12-30/LOCKED_ADAPTERS.md) · [ADAPTER-NOTES.md](reports/overnight-2026-12-30/ADAPTER-NOTES.md) · [blind.json](reports/overnight-2026-12-30/blind.json) · [study_blind.py](fastcycle/study_blind.py)

## cpu-deployment

**Can an 8-bit file serve small CPU batches faster?**

2026-12-30 · engineering · completed · backfill

**Method**

Check CPU and GPU responses on 12 synthetic requests across four configurations. Time two cold CPU processes per condition with compressed versus expanded matrices.

**Result**

All 48 paired records agreed. Expansion accelerated shared and short paths by 10.1× and 14.5× with peak memory up to 726 MiB. Both adapter configurations produced two empty answers in four generation requests.

**Decision and limits**

Expose empty responses and offer CPU expansion when memory allows. Synthetic timing provides no accuracy evidence.

[CPU.md](reports/overnight-2026-12-30/CPU.md)

## choice-verifier

**Could independent scoring or hard replay repair weak choices?**

2026-12-30 12:50–12:55 · development · completed · backfill

**Method**

Compare independent scoring, strongest-rival margin, residual verification, hard replay and confidence gating on two seeds. Hold 298 non-choice answers fixed.

**Result**

Independent reached 414 and 423 of 1,021. Margin scored 419 and 423. Hard replay with gating reached 433 and 439 versus 434 at start. Averaging the gated replay logits gained 32 and lost 31 of 723 choices.

**Decision and limits**

No scorer met the five-hit threshold on both seeds. Keep the shared two-order mean and include the verifier only as an exploratory comparator.

[CHOICES.md](reports/gap-2026-12-30/CHOICES.md) · [candidates.json](reports/gap-2026-12-30/candidates.json) · [study_candidates.py](fastcycle/study_candidates.py)

## depth-screen

**Would growing the shared model preserve its skills while learning?**

2026-12-30 12:55–13:09 · development · completed · backfill

**Method**

Insert initially function-preserving blocks and train 12, 26 or 48 layers for 300 updates on identical batches per seed. Start from the shared model at 434/1,021.

**Result**

98M scored 436 and 437, 197M scored 443 twice, and 352M scored 423 and 409 of 1,021. The 197M gains of nine hid 45/36 and 46/37 wins/losses.

**Decision and limits**

Test 197M longer with matched controls. Drop the 352M direction for now. None of the larger models entered the Qwen panel.

[DEPTH.md](reports/gap-2026-12-30/DEPTH.md) · [depth.json](reports/gap-2026-12-30/depth.json) · [diagnostic.json](reports/gap-2026-12-30/diagnostic.json) · [study_depth.py](fastcycle/study_depth.py)

## reference-gap

**Which tasks accounted for the remaining gap to Qwen?**

2026-12-30 13:09–13:20 · internal · completed · backfill

**Method**

Compare shared, short, gated, assisted and two local Qwen systems once on 216 additional groups from 27 sources. Lock policies before grading.

**Result**

Correct totals were 96, 98, 97, 102, 145 for Qwen 4 and 155 for Qwen 3.8. Short gained three and lost one versus shared, +0.93 points with 95% interval −0.93 to +2.78. Against the short-answer SLM, Qwen 3.8 gained 78 and lost 21. Choices contributed 50 of the 57 net hits.

**Decision and limits**

Retire the panel. Keep assistance separate and prioritize choice accuracy. The verifier cost extra time and lost a hit.

[PROTOCOL.md](reports/gap-2026-12-30/PROTOCOL.md) · [REPORT.md](reports/gap-2026-12-30/REPORT.md) · [panel.json](reports/gap-2026-12-30/panel.json) · [study_gap.py](fastcycle/study_gap.py)

## long-depth

**Did the 197M advantage survive longer training and external testing?**

2026-12-30 13:56–14:16 · external · completed · backfill

**Method**

Train matched 98M and 197M continuations for 1,800 updates per seed using margin, span and language losses. Compare to the shared start on 768 screened MMLU test items from 12 subjects, averaging two option orders.

**Result**

External hits were 203 at start, 205 and 216 for 98M, 206 and 211 for 197M. Paired size differences were +1 and −5, both intervals spanning zero. Larger development totals fell to 407 and 402 of 1,021 at about twice the training time.

**Decision and limits**

Reject a size advantage under this recipe. The earlier screen used a different mix and objective. Over 99% of steps exceeded the norm clip. Retire this sample and avoid official MMLU claims.

[PROTOCOL.md](reports/long197-2026-12-30/PROTOCOL.md) · [REPORT.md](reports/long197-2026-12-30/REPORT.md) · [aggregate.json](reports/long197-2026-12-30/aggregate.json) · [choices.json](reports/long197-2026-12-30/choices.json) · [study_long.py](fastcycle/study_long.py)

## optimization

**Could loss, learning rate or freezing explain accuracy losses?**

2026-12-30 15:06–15:25 · development · completed · backfill

**Method**

Reuse the two 98M margin controls. Run six matched fits with plain cross-entropy, quarter learning rate or frozen embeddings and first eight layers.

**Result**

Margin scored 417 and 424, plain 416 and 419, quarter rate 425 and 431, frozen 429 and 434 of 1,021. Freezing reduced peak MLX memory by about 29%. No fit beat the shared start of 434.

**Decision and limits**

Use freezing to limit regression and cost in the next data study. Overall difference intervals included zero.

[PROTOCOL.md](reports/ablation-2026-12-30/PROTOCOL.md) · [REPORT.md](reports/ablation-2026-12-30/REPORT.md) · [aggregate.json](reports/ablation-2026-12-30/aggregate.json) · [study_ablation.py](fastcycle/study_ablation.py)

## data-curriculum

**Could filtering, curriculum or repetition improve learning?**

2026-12-30 19:11–19:57 · development · completed · backfill

**Method**

Train eight 3,200-step fits with frozen lower layers. Compare Raw, Clean with filters and interleaving, Ordered with identical Clean batches sorted by initial loss, and Repeat with 240 facts shown eight times instead of 1,920 once.

**Result**

Raw scored 441 and 437, Clean 426 and 428, Ordered 429 and 432, Repeat 431 and 427 of 1,021 versus 434 at start. Repeat raised original recall from 3 to 28 of 96 on both seeds. Changing the instruction erased all 28 hits.

**Decision and limits**

Investigate prompt-sensitive memorization and separate filtering from sampling. The combined Clean comparison confounds both. Raw gains had intervals spanning zero.

[PROTOCOL.md](reports/learning-2026-12-30/PROTOCOL.md) · [TRAINING.md](reports/learning-2026-12-30/TRAINING.md) · [aggregate.json](reports/learning-2026-12-30/aggregate.json) · [study_learning.py](fastcycle/study_learning.py)

## repetition

**Do spaced practice and varied instructions improve retention?**

2026-12-30 19:57–20:09 · recall · completed · backfill

**Method**

Train six adapters with 32 exposures per fact. Compare blocked practice, spacing and spacing with varied headers on the same 240 training questions.

**Result**

Original hits were 52 and 47 blocked, 153 and 158 spaced, 104 and 110 varied. Under a new instruction, spaced scored 4 and 3, varied 104 and 107. Both varied fits solved the same one of 30 factual development questions.

**Decision and limits**

Vary headers to test recall across prompts. The questions stayed identical and varied practice cost original hits. Check an independent cohort of training facts with new wording.

[RECALL_PROTOCOL.md](reports/learning-2026-12-30/RECALL_PROTOCOL.md) · [RECALL.md](reports/learning-2026-12-30/RECALL.md) · [recall.json](reports/learning-2026-12-30/recall.json) · [study_recall.py](fastcycle/study_recall.py)

## average-weights

**Can averaging weights and changing option order improve selection?**

2026-12-30 20:09–20:13 · development · completed · backfill

**Method**

Cross the shared start, the two Raw endpoints averaged and all eight averaged with Dual, Balanced and Calibrated choice policies. Use the fixed selection rule on nine development readouts.

**Result**

Raw mean with Dual scored 441/1,021 versus 434, with 28 wins and 21 losses. Its 95% interval was −0.69 to +1.96 points. The all-fit Dual mean scored 434. More expensive choice policies lost hits.

**Decision and limits**

Lock Raw mean with Dual before the new panel. Nine-way selection adds uncertainty. Keep the shared control.

[SELECTION.md](reports/learning-2026-12-30/SELECTION.md) · [SELECTION_RESULTS.md](reports/learning-2026-12-30/SELECTION_RESULTS.md) · [merge.json](reports/learning-2026-12-30/merge.json) · [study_merge.py](fastcycle/study_merge.py)

## recall-rewrites

**Would instruction variation survive a simultaneous question rewrite?**

2026-12-30 20:14–20:26 · recall · completed · backfill

**Method**

Use 240 other training facts from the previous single-pass study. Match 32 presentations per fact and test two seeds with fixed versus varied instructions. Evaluate four prompt forms plus 96 omitted controls.

**Result**

Under both changes, fixed scored 4 and 6 versus 100 and 93 varied. Original recall fell from 164 and 165 to 124 and 128. Omitted controls did not improve.

**Decision and limits**

This measures recall under template changes. The rewrite rules were not individually reviewed. Avoid comparing absolute scores across cohorts.

[CACHE_PROTOCOL.md](reports/learning-2026-12-30/CACHE_PROTOCOL.md) · [CACHE.md](reports/learning-2026-12-30/CACHE.md) · [cache.json](reports/learning-2026-12-30/cache.json) · [study_cache.py](fastcycle/study_cache.py)

## training-cache

**Can repeatedly used frozen activations reduce training cost?**

2026-12-30 20:14–20:26 · engineering · completed · backfill

**Method**

Within the same recall-rewrites run, compare direct versus cached execution on both seeds. Include cache construction in measured training time.

**Result**

Training accelerated 1.20× and 1.23×. All 2,112 paired probe outputs matched. All 36 adapter tensors differed slightly on each seed. Peak MLX memory increased from 1,735 to about 2,009 MiB.

**Decision and limits**

Use the same cache implementation on all arms of the next study. Do not count execution variants as additional seeds or assume numerical identity.

[CACHE_PROTOCOL.md](reports/learning-2026-12-30/CACHE_PROTOCOL.md) · [CACHE.md](reports/learning-2026-12-30/CACHE.md) · [cache.json](reports/learning-2026-12-30/cache.json)

## raw-panel

**Did the selected Raw mean outperform the shared start?**

2026-12-30 20:26–20:30 · internal · completed · backfill

**Method**

Freeze model choice and both response journals before grading a separate 997-group internal sample. Compare identical routes under a 256-token limit.

**Result**

Raw mean scored 399/997 versus 396, 21 wins and 18 losses. The paired 95% interval was −0.90 to +1.51 points. Length stops dropped from 23 to zero. The 182 generative answers used 386 tokens versus 9,329.

**Decision and limits**

Retire the panel. The shorter outputs are useful but accuracy remains inconclusive. No Qwen comparison on this panel.

[PANEL_PROTOCOL.md](reports/learning-2026-12-30/PANEL_PROTOCOL.md) · [PANEL.md](reports/learning-2026-12-30/PANEL.md) · [evening.json](reports/learning-2026-12-30/evening.json) · [study_evening.py](fastcycle/study_evening.py)

## filter-only

**Did filtering or interleaving account for the Clean regression?**

2026-12-30 20:30–20:45 · development · completed · backfill

**Method**

Run two Filter fits on ordinary shuffled queues with the same eligible pool as Clean. Compare with saved Raw and Clean results. Reconstruct the choice queues after scoring.

**Result**

Filter scored 442 and 443 of 1,021 versus Raw 441 and 437 and Clean 426 and 428. Filter and Clean shared only 203/7,196 and 140/6,802 sampled choice prompts. Filtering gains were uncertain.

**Decision and limits**

Correct the interpretation of Clean. The finite draw changed as well as order. Require identical whole-batch multisets before attributing an effect to ordering.

[FILTER_PROTOCOL.md](reports/learning-2026-12-30/FILTER_PROTOCOL.md) · [FILTER.md](reports/learning-2026-12-30/FILTER.md) · [filter.json](reports/learning-2026-12-30/filter.json) · [queues.json](reports/learning-2026-12-30/queues.json) · [study_filter.py](fastcycle/study_filter.py)

## raw-curriculum

**Would the identical-batch curriculum help on Raw queues?**

2026-12-30 20:45 · development · unstarted · backfill

**Method**

Prepare a two-seed permutation of 1,600 frozen Raw choice batches per seed within 400-update windows. Keep non-choice slots unchanged.

**Result**

The synthetic permutation test passed. Filter ended at 20:45:41, too late to fit the 900-second budget before 21:00. Zero model runs and no accuracy measurement.

**Decision and limits**

Close without a start or extension. Keep separate from the completed Ordered versus Clean experiment.

[CURRICULUM_PROTOCOL.md](reports/learning-2026-12-30/CURRICULUM_PROTOCOL.md) · [FILTER.md](reports/learning-2026-12-30/FILTER.md) · [study_curriculum.py](fastcycle/study_curriculum.py)

## acquisition

**Does spacing help when every training batch is identical across orders?**

2026-12-30 21:50–22:01 · recall · completed · backfill

**Method**

Train 16 rank-16 adapters on complementary halves of 192 TriviaQA training facts. Cross spacing and question rewriting over two seeds. Match token and mask bytes with multiplicity per 96-step window. Change the median practice gap from three to twelve steps.

**Result**

With both prompt changes, plain spaced scored 15 and 17 versus clustered 9 and 14 of 192. Rewritten spaced scored 16 and 17 versus 8 and 12. Omitted targets scored zero. Two of four spacing intervals included zero. All adapters scored 0/30 on separate development facts.

**Decision and limits**

Keep the default. Each score combines complementary adapters. In plain spaced seed two, 104 of 175 misses repeated another taught answer. Test association errors separately from recall. No measured improvement on new questions.

[PROTOCOL.md](reports/acquisition-2026-12-30/PROTOCOL.md) · [REPORT.md](reports/acquisition-2026-12-30/REPORT.md) · [aggregate.json](reports/acquisition-2026-12-30/aggregate.json) · [diagnostic.json](reports/acquisition-2026-12-30/diagnostic.json) · [study_acquisition.py](fastcycle/study_acquisition.py)

## answer-binding

**Can contrast at branching answer tokens reduce confusion between taught facts?**

2026-12-30 22:33–04:30 · recall · unstarted · prospective

**Method**

Cross uniform and same-type batches with ordinary versus prefix discrimination loss. Match per-round exposure on two seeds and both complementary halves of the prior 192 training facts. Compare greedy generation only.

**Result**

Verified 240 study inputs. Charge stayed at 7–9% from preparation to the latest possible start on 31 December. Zero of 16 fits, zero of 6,144 updates and no evaluations ran.

**Decision and limits**

Closed with STOP when the full hour no longer fit. No inference about the methods and no retry. Retain the September default.

[PROTOCOL.md](reports/binding-2026-12-30/PROTOCOL.md) · [study_binding.py](fastcycle/study_binding.py) · [binding_data.py](fastcycle/binding_data.py) · [binding_worker.py](fastcycle/binding_worker.py) · [binding_launch.py](fastcycle/binding_launch.py) · [power_budget.py](fastcycle/power_budget.py) · [REPORT.md](reports/binding-2026-12-30/REPORT.md) · [preparation.json](reports/binding-2026-12-30/preparation.json)

## choice-review

**Can disagreement and score gaps identify choice answers worth reviewing?**

2026-12-30 22:39 · diagnostic · completed · post-hoc

**Method**

Regrade all possible rendered options on the same 723 nonpilot questions. Replay saved forward and reversed logits for the shared, Raw mean and all-fit mean models. Stratify by number of choices.

**Result**

Shared accuracy was 316/587 on agreement versus 47/136 on disagreement. Narrow gaps scored 93/252 and wide gaps 169/240, but 232 of 240 wide gaps were binary or three-way choices.

**Decision and limits**

Expose diagnostics as optional review information only. Runner-up switching failed to generalize even between weight averages. The gap is uncalibrated.

[REPORT.md](reports/choice-audit-2026-12-30/REPORT.md) · [aggregate.json](reports/choice-audit-2026-12-30/aggregate.json) · [merge.json](reports/learning-2026-12-30/merge.json) · [choice_details.py](fastcycle/choice_details.py) · [CHAT.md](CHAT.md)

## choice-concordance

**Do score gaps still distinguish mistakes within the same source and option count?**

2026-12-31 00:06–00:07 · diagnostic · completed · post-hoc

**Method**

Reconstruct all correct versus incorrect pairs from the 723 saved choice predictions per network. Compare the raw margin and order agreement, with half credit for ties.

**Result**

Shared margin concordance fell from 66.49% pooled to 58.50% on 4,653 within-source pairs. On four or more options the three networks ranged from 52.28% to 53.46%.

**Decision and limits**

Keep review information optional. Reused pairs are dependent and the margin is uncalibrated. Each source used a single option count.

[PAIRS.md](reports/choice-audit-2026-12-30/PAIRS.md) · [pairs.json](reports/choice-audit-2026-12-30/pairs.json) · [aggregate.json](reports/choice-audit-2026-12-30/aggregate.json)

## lexical-choices

**Can a small text classifier complement the shared SLM on choice questions?**

2026-12-31 13:52–13:58 · development · unstarted · prospective

**Method**

Train a position-independent CPU scorer on Fresh47 training examples. Compare it alone and at two fixed additive strengths against the saved two-order shared logits on 723 nonpilot development choices.

**Result**

Preparation yielded 78,889 examples across 27 sources. SNLI retained 3,507, above the 3,500 cap. STOP placed before any fit or model evaluation.

**Decision and limits**

Preserve the original snapshot, fix the reservoir boundary in a new module and register a separate capped study. No model result.

[PROTOCOL.md](reports/lexical-2026-12-31/PROTOCOL.md) · [study_lexical.py](fastcycle/study_lexical.py) · [lexical.py](fastcycle/lexical.py) · [lexical_worker.py](fastcycle/lexical_worker.py) · [lexical_launch.py](fastcycle/lexical_launch.py) · [preparation.json](reports/lexical-2026-12-31/preparation.json)

## reservoir-boundary

**How many extra examples were retained by the December training reservoir?**

2026-12-31 13:59 · diagnostic · completed · post-hoc

**Method**

Rebuild both pools on the same input stream and seed. Compare prompt, answer and group digests in each source after split checks.

**Result**

Across 38 sources the historical pool retained 120,592 versus 120,535. There were 57 trailing records across 23 sources. The remaining records matched exactly in order.

**Decision and limits**

Use the capped sampler for future draws. This comparison cannot quantify the effect on fitted models. Preserve prior evidence and batches.

[RESERVOIR.md](reports/lexical-2026-12-31/RESERVOIR.md) · [reservoir.json](reports/lexical-2026-12-31/reservoir.json) · [long_data.py](fastcycle/long_data.py) · [bounded_pool.py](fastcycle/bounded_pool.py)

## capped-choices

**Does the lexical scorer complement shared predictions when the training reservoir obeys the source limit?**

2026-12-31 14:15:50–14:16:21 · development · completed · prospective

**Method**

Repeat the fixed design with a strict reservoir cap before all filters. No previous fit or evaluation took place. Keep the two additive weights, original shared score hashes and 723 choices fixed.

**Result**

Trained on 78,852 examples. Shared / lexical / half / full scored 363 / 328 / 372 / 360 of 723. Primary +9 (62 wins, 53 losses), but 97 versus 104 of 277 with four or more options.

**Decision and limits**

The primary blend failed the large-choice safeguard. No advancement of the all-item blend. No default change. The two-to-three-choice breakdown is exploratory.

[CAPPED_PROTOCOL.md](reports/lexical-2026-12-31/CAPPED_PROTOCOL.md) · [PROTOCOL.md](reports/lexical-2026-12-31/PROTOCOL.md) · [study_capped.py](fastcycle/study_capped.py) · [bounded_pool.py](fastcycle/bounded_pool.py) · [capped_worker.py](fastcycle/capped_worker.py) · [capped_launch.py](fastcycle/capped_launch.py) · [reservoir.json](reports/lexical-2026-12-31/reservoir.json) · [REPORT.md](reports/lexical-2026-12-31/REPORT.md) · [aggregate.json](reports/lexical-2026-12-31/aggregate.json)

## specialist-panel

**Can separate binary and three-way classifiers with bounded corrections improve the shared SLM on new groups?**

2026-12-31 14:21–14:22 · internal · failed · prospective

**Method**

Lock two train-only CPU fits and a clipped correction before a private draw. Compare the shared SLM, specialist alone and bounded combination on new two- and three-option groups from familiar sources.

**Result**

Preparation stopped at the sample and source gate. No seed or requests persisted. No fit, predictions or scores.

**Decision and limits**

Preserve STOP. No redraw, relaxed minimum or promotion. Keep the remaining eligible population out of independent tests.

[PROTOCOL.md](reports/specialists-2026-12-31/PROTOCOL.md) · [study_specialists.py](fastcycle/study_specialists.py) · [specialist.py](fastcycle/specialist.py) · [specialist_worker.py](fastcycle/specialist_worker.py) · [specialist_launch.py](fastcycle/specialist_launch.py) · [REPORT.md](reports/specialists-2026-12-31/REPORT.md)

## specialist-capacity

**Could any draw meet the ten-source specialist requirement?**

2026-12-31 14:23 · diagnostic · completed · post-hoc

**Method**

Count unique development groups after the private exclusion, context and format filters. Apply the 200-group ceiling before key checks or cross-item deduplication.

**Result**

At most 1,447 groups in nine of 19 sources. The tenth source was impossible. Exact draw counts are unknown.

**Decision and limits**

Preflight source capacity before sampling. A passing upper bound still requires a full draw check.

[REPORT.md](reports/specialists-2026-12-31/REPORT.md) · [capacity.json](reports/specialists-2026-12-31/capacity.json)

## binding-cpu

**Can forcing discrimination between competing next tokens reduce wrong factual bindings on this CPU run?**

2026-12-31 14:45:42–15:27:59 · recall · completed · prospective

**Method**

Train 16 rank-16 adapters on a shared FP32 parent, crossing mixed and same-type grouping with two losses on both halves of 192 spent facts and two seeds. Score all four prompt forms and 30 separate factual questions per model.

**Result**

All 6,144 CPU updates completed. Extra loss reduced mixed-batch substitutions from 104 to 9 and 103 to 19 but reduced joint recall from 19 to 14 and 18 to 12 of 192. All 16 fits scored 0/30 on separate facts.

**Decision and limits**

Reject the added loss for advancement. The grouping effect is inconclusive. No default change.

[PROTOCOL.md](reports/binding-cpu-2026-12-31/PROTOCOL.md) · [PROTOCOL.md](reports/binding-2026-12-30/PROTOCOL.md) · [study_day.py](fastcycle/study_day.py) · [day_worker.py](fastcycle/day_worker.py) · [day_launch.py](fastcycle/day_launch.py) · [cpu_reserve.py](fastcycle/cpu_reserve.py) · [REPORT.md](reports/binding-cpu-2026-12-31/REPORT.md) · [aggregate.json](reports/binding-cpu-2026-12-31/aggregate.json)

## answer-memory

**Can a learned answer memory improve on word matching without returning taught answers indiscriminately?**

2026-12-31 15:29:22–15:30:07 · recall · completed · prospective

**Method**

Fit word, frozen shared encoder and combined ridge classifiers with abstention on complementary halves of 192 spent training facts. Compare changed formulations, omitted questions, edited relations and development coverage.

**Result**

Words and combined each scored 192/192 on changed wording and header, yet both repeated the original target on 192/192 relation edits. Shared-only accepted zero joint answers, with 22 correct when forced.

**Decision and limits**

Reject the combined head. Assisted recall was saturated by word matching. The edits diagnose insensitivity and have no gold labels.

[PROTOCOL.md](reports/memory-2026-12-31/PROTOCOL.md) · [answer_memory.py](fastcycle/answer_memory.py) · [study_memory.py](fastcycle/study_memory.py) · [memory_worker.py](fastcycle/memory_worker.py) · [memory_launch.py](fastcycle/memory_launch.py) · [REPORT.md](reports/memory-2026-12-31/REPORT.md) · [aggregate.json](reports/memory-2026-12-31/aggregate.json)

## prompt-readout

**Does a prompt vector improve free generation when added to a trainable residual output layer?**

2026-12-31 15:30:52–15:38:19 · recall · completed · prospective

**Method**

Compare eight matched causal fits on the spent 192 facts. Freeze the shared model and cache supervised token states. Cross local versus persistent prompt signals, two halves and two seeds with the same 712,704 trainable parameters.

**Result**

Across 3,072 CPU updates, persistent versus local scored 40 versus 48 and 37 versus 36 out of 192 taught facts with both changes. All eight fits scored 0/30 on separate development facts.

**Decision and limits**

Do not advance the persistent path. The efficient local readout merits study on a different cohort. Recall alone cannot establish transfer.

[PROTOCOL.md](reports/readout-2026-12-31/PROTOCOL.md) · [prompt_readout.py](fastcycle/prompt_readout.py) · [study_readout.py](fastcycle/study_readout.py) · [readout_worker.py](fastcycle/readout_worker.py) · [readout_launch.py](fastcycle/readout_launch.py) · [REPORT.md](reports/readout-2026-12-31/REPORT.md) · [aggregate.json](reports/readout-2026-12-31/aggregate.json)

## context-choice

**Do pooled contextual features improve the SLM's choice head while protecting larger answer sets?**

2026-12-31 15:39:08–16:12:52 · development · completed · prospective

**Method**

Encode original training examples in two orders, then fit two small neural corrections to frozen choice logits. Report each seed and their mean on the same 723 development items, including both size groups.

**Result**

Trained two heads on 23,943 examples. Control, seeds 1 and 2, and mean scored 363, 363, 354 and 357 of 723. Mean gained one on smaller sets and lost seven on larger ones. The CPU control matched all saved decisions.

**Decision and limits**

Reject the corrections for advancement. The subgroups are confounded by source, and the intervals all include zero.

[PROTOCOL.md](reports/context-choice-2026-12-31/PROTOCOL.md) · [context_choice.py](fastcycle/context_choice.py) · [study_context.py](fastcycle/study_context.py) · [context_worker.py](fastcycle/context_worker.py) · [context_launch.py](fastcycle/context_launch.py) · [REPORT.md](reports/context-choice-2026-12-31/REPORT.md) · [aggregate.json](reports/context-choice-2026-12-31/aggregate.json)

## fact-capacity

**Which acquisition categories still have enough distinct training answers for a new comparison?**

2026-12-31 15:40:50–15:41:10 · diagnostic · completed · post-hoc

**Method**

Recheck the original training split, prior exposures, conflicts, excluded groups, short answers and token limits before drawing a cohort.

**Result**

Answer ceilings were 270 authors, 76 years, 43 composers, 14 countries and four directors.

**Decision and limits**

Only authors can support a homogeneous set of 192. Enforce all joint uniqueness checks during any actual selection.

[fact_pool.py](fastcycle/fact_pool.py) · [CAPACITY.md](reports/author-pairs-2026-12-31/CAPACITY.md) · [capacity.json](reports/author-pairs-2026-12-31/capacity.json)

## author-pairs

**Can a learned slot selector answer practiced author questions when the partner, order and wording change?**

2026-12-31 16:13:47–16:25:03 · recall · completed · prospective

**Method**

Select 192 original training facts outside earlier cohorts. Compare uniform and learned pooling in eight matched full-vocabulary causal readouts. Require all four responses on each new pair to be correct.

**Result**

On 96 new author pairs with changed wording, learned versus uniform solved 7 versus 0 pairs on seed one and 0 versus 0 on seed two. The second seed always favored the first slot. Omitted accuracy was zero.

**Decision and limits**

Reject advancement. The learned path was sensitive to seed. These are practiced facts in a structured format.

[PROTOCOL.md](reports/author-pairs-2026-12-31/PROTOCOL.md) · [author_data.py](fastcycle/author_data.py) · [author_head.py](fastcycle/author_head.py) · [study_authors.py](fastcycle/study_authors.py) · [authors_worker.py](fastcycle/authors_worker.py) · [authors_launch.py](fastcycle/authors_launch.py) · [REPORT.md](reports/author-pairs-2026-12-31/REPORT.md) · [aggregate.json](reports/author-pairs-2026-12-31/aggregate.json)

## support-capacity

**Can other MMLU subjects support a separate comparison without reusing the historical draw?**

2026-12-31 16:15–16:16 · diagnostic · completed · post-hoc

**Method**

Inspect subject counts, visible options, length and retired stem overlap without reading keys, drawing or running a model.

**Result**

Twelve different subjects had 52–480 eligible rows each before the full exclusion scan.

**Decision and limits**

Require at least 800 total and ten subjects after corpus and within-draw checks. The ceilings alone do not guarantee eligibility.

[PROTOCOL.md](reports/support-2026-12-31/PROTOCOL.md)

## external-support

**Does adding lexical evidence from training documents improve the shared SLM on a new set of MMLU subjects?**

2026-12-31 16:26:06–16:28:48 · external · completed · prospective

**Method**

Lock four policies before a screened private draw. Compare the dual-order SLM, prior correction, independent retrieval scorer and evidence correction. Fit weights only on original training records.

**Result**

On 923 new MMLU questions in twelve other subjects, shared, prior, independent and supported scored 254, 254, 256 and 259. Primary +0.54 points with interval −1.08 to +2.28. Versus prior the interval was −0.43 to +1.63.

**Decision and limits**

Neither contrast met the advancement rule. Do not adopt or tune on these 923 retired questions. This is a local external sample.

[PROTOCOL.md](reports/support-2026-12-31/PROTOCOL.md) · [support_panel.py](fastcycle/support_panel.py) · [support_rank.py](fastcycle/support_rank.py) · [study_support.py](fastcycle/study_support.py) · [support_worker.py](fastcycle/support_worker.py) · [support_launch.py](fastcycle/support_launch.py) · [REPORT.md](reports/support-2026-12-31/REPORT.md) · [aggregate.json](reports/support-2026-12-31/aggregate.json)

## selector-scale

**Does scaling learned gate logits prevent routing collapse on six new seeds?**

2026-12-31 16:36:04–16:57:53 · recall · completed · prospective

**Method**

Fit ordinary and scaled selectors on the same spent paired questions in 24 matched fits. Require both halves to weight both requested slots correctly. Compare a shared prompt cache with independent decoding on a fixed subset.

**Result**

Stable routing rose from 1/6 to 6/6 seeds, sign p=0.0625. Median +1.5 fully solved pairs of 96. Omitted accuracy stayed zero. All 2,304 compared outputs matched, shared decoding took 78.89 versus 129.81 seconds.

**Decision and limits**

Meets the follow-up rule on practiced author questions. Keep the existing default. The measured cache gain applies to repeated decoding with 24 heads.

[PROTOCOL.md](reports/scale-2026-12-31/PROTOCOL.md) · [scale_head.py](fastcycle/scale_head.py) · [shared_prefix.py](fastcycle/shared_prefix.py) · [study_scale.py](fastcycle/study_scale.py) · [scale_launch.py](fastcycle/scale_launch.py) · [scale_worker.py](fastcycle/scale_worker.py) · [REPORT.md](reports/scale-2026-12-31/REPORT.md) · [aggregate.json](reports/scale-2026-12-31/aggregate.json)

## token-interaction

**Can matching option tokens to stem tokens improve choice accuracy beyond a uniform average?**

2026-12-31 17:00:49–17:02:20 · development · completed · prospective

**Method**

Train four small neural heads over frozen token embeddings with paired batches and seeds. Compare uniform and attention corrections to shared dual-order logits on 723 reused choices. Check permutation equivariance.

**Result**

Shared 363/723, uniform 365 and 362, mean 360. Attention 360 and 361, mean 362. Primary +3/446 small, −4/277 larger. Reversed corrections matched exactly. Four fits and 4,500 updates took 91.77 seconds with existing logits.

**Decision and limits**

Failed the overall, seed and large-set criteria. Keep shared. The screen reused development and clipped 180 question stems for the new head.

[PROTOCOL.md](reports/interaction-2026-12-31/PROTOCOL.md) · [study_interaction.py](fastcycle/study_interaction.py) · [interaction_head.py](fastcycle/interaction_head.py) · [interaction_worker.py](fastcycle/interaction_worker.py) · [interaction_launch.py](fastcycle/interaction_launch.py) · [REPORT.md](reports/interaction-2026-12-31/REPORT.md) · [aggregate.json](reports/interaction-2026-12-31/aggregate.json)

## field-weighting

**Can weighting distinctive question tokens and increasing the question signal improve paired recall?**

2026-12-31 17:08:09–17:52:23 · recall · completed · prospective

**Method**

Compare four scaled selectors in 48 matched fits across six seeds. Count fully solved swapped pairs, wrong-author substitutions and stability. Check shared decoding against independent calls on fixed batches.

**Result**

Fully solved rephrased pairs out of 96 were 2–6 for the scaled base, 8–16 with frequency weighting, 6–12 with double weight and 16–21 with both. Combined gained on every seed, median +15, sign p=0.03125. All omitted conditions scored zero.

**Decision and limits**

Passes the replication rule on spent author questions. More length stops with both changes, 140 vs 28 across all repeated evaluations. Test separate practice material and retain the default.

[PROTOCOL.md](reports/weighting-2026-12-31/PROTOCOL.md) · [study_weighting.py](fastcycle/study_weighting.py) · [field_weights.py](fastcycle/field_weights.py) · [paired_engine.py](fastcycle/paired_engine.py) · [paired_audit.py](fastcycle/paired_audit.py) · [weighting_worker.py](fastcycle/weighting_worker.py) · [weighting_launch.py](fastcycle/weighting_launch.py) · [REPORT.md](reports/weighting-2026-12-31/REPORT.md) · [aggregate.json](reports/weighting-2026-12-31/aggregate.json)

## similar-distractors

**Does the combined field weighting method work on other practiced facts when paired with lexically similar questions?**

2026-12-31 17:54:41–18:17:47 · recall · completed · prospective

**Method**

Freeze 96 new pairs from original training. Teach the facts with different partners. Compare two scaled selectors under both display orders and both markers on six new seeds with and without a neutral wrapper.

**Result**

The combined method solved 14–19 of 96 wrapped pairs vs 4–10, improving all six seeds by a median of 11. Other-answer substitutions fell 545 to 293. Practiced accuracy declined and 16-token stops rose from 148 to 837 across repeated evaluations.

**Decision and limits**

Passes on different practice material but omitted accuracy stays zero. Retain the default and test the predeclared position mechanism.

[PROTOCOL.md](reports/neighbors-2026-12-31/PROTOCOL.md) · [study_neighbors.py](fastcycle/study_neighbors.py) · [neighbor_pool.py](fastcycle/neighbor_pool.py) · [neighbors_worker.py](fastcycle/neighbors_worker.py) · [neighbors_launch.py](fastcycle/neighbors_launch.py) · [REPORT.md](reports/neighbors-2026-12-31/REPORT.md) · [aggregate.json](reports/neighbors-2026-12-31/aggregate.json)

## answer-position

**Can a fixed relative answer position reduce cutoffs without degrading practiced recall?**

2026-12-31 18:19:51–19:14:51 · recall · interrupted · prospective

**Method**

Compare the same combined readout with and without a deterministic position signal on two spent cohorts. Use four new matched seeds per cohort, check greedy token equivalence and require separate accuracy safeguards.

**Result**

Both methods finished all 32 fits and 12,288 updates. The guard rested on AC until the fixed deadline. The worker saved 18,432 of 18,432 author and 9,216 of 18,432 similar-distractor sequences. No grades.

**Decision and limits**

Preserve STOP. No effect estimate for length, quality or speed. No extension, retry or adoption.

[PROTOCOL.md](reports/position-2026-12-31/PROTOCOL.md) · [study_position.py](fastcycle/study_position.py) · [position_head.py](fastcycle/position_head.py) · [position_worker.py](fastcycle/position_worker.py) · [position_launch.py](fastcycle/position_launch.py) · [REPORT.md](reports/position-2026-12-31/REPORT.md) · [incomplete.json](reports/position-2026-12-31/incomplete.json)

## pack-continuations

**Can active-row packing reduce repeated CPU decoding time without changing any tokens?**

2026-12-31 19:05 · engineering · unstarted · prospective

**Method**

Compare shared prefill to grouped continuation packing over 24 frozen readouts on synthetic prompts. Alternate execution order and audit every output, active row count, timing and peak memory.

**Result**

No start or timing. The position run still held the lease during a battery rest when the 1,200-second budget ceased to fit. Tiny synthetic equivalence tests passed.

**Decision and limits**

Preserve STOP. No full-size speed, memory or equivalence claim. Keep the existing decoder.

[PROTOCOL.md](reports/packing-2026-12-31/PROTOCOL.md) · [study_packing.py](fastcycle/study_packing.py) · [packed_prefix.py](fastcycle/packed_prefix.py) · [packing_worker.py](fastcycle/packing_worker.py) · [packing_launch.py](fastcycle/packing_launch.py) · [REPORT.md](reports/packing-2026-12-31/REPORT.md)

## cutoff-bounds

**Could length stops alone explain the loss on original pairings or the improved pair scores after changing the prompts?**

2026-12-31 19:20 · diagnostic · completed · post-hoc

**Method**

Bound changes to truncated answers only, allowing either method perfect repairs in each training half. Reuse public counts from the two completed six-seed studies.

**Result**

Even with all its cutoffs repaired the combined method loses 2–16 and 26–58 correct practiced answers of 384. Favoring the base still leaves gains of at least 11 and 2 fully solved changed pairs of 96 on every seed of the respective cohorts.

**Decision and limits**

Require separate safeguards for practiced accuracy and length stops. These are deterministic bounds on reused observations.

[REPORT.md](reports/cutoffs-2026-12-31/REPORT.md) · [bounds.json](reports/cutoffs-2026-12-31/bounds.json) · [REPORT.md](reports/weighting-2026-12-31/REPORT.md) · [REPORT.md](reports/neighbors-2026-12-31/REPORT.md)

## panel-planning

**How often would a future paired test detect a two-point accuracy gain?**

2026-12-31 19:41 · diagnostic · completed · post-hoc

**Method**

Compute the probability of a positive two-sided exact McNemar result at 5% for independent groups. Use 7% differing correctness as one scenario motivated by the support study and 15% as a sensitivity case.

**Result**

For a hypothetical two-point gain, 923 independent groups give 59.35% or 31.82% power and 2,000 give 91.50% or 61.66% under the two scenarios.

**Decision and limits**

Set the target effect and check group capacity before sampling. The calculation does not account for clustering, stratified sampling or model selection. No new draw or model result.

[REPORT.md](reports/panel-planning-2026-12-31/REPORT.md) · [REPORT.md](reports/support-2026-12-31/REPORT.md)

## scratch197

**Can a 197M causal decoder learn the mixed task distribution from random initialization in the first overnight window?**

2026-12-31 20:28:41–06:58:05 · training · completed · prospective

**Method**

Train all 26 layers on filtered Fresh47 with a fresh optimizer and sampler. Compare fixed development answer loss with step zero. Single seed, battery-aware admission and pacing, absolute stop 1 January at 07:00 CET. Supervisor queued at 20:28:41. Training began at 22:09:50 CET after charge recovered to 60%. Verified 196,648,704 parameters and a step-ten checkpoint with optimizer and sampler state.

**Result**

28,834 updates and 52,716,294 tokens in 8 h 48 min after admission. Mean fixed development answer loss fell from 9.81079 to 1.63708 across 31 sources at update 28,460. Battery stayed at or above 60% during training and ended at 100%. Final sampler replay and checkpoint audit passed.

**Decision and limits**

Preserve the final chronological checkpoint. Learning from scratch is evident on repeated batches. A matched 12-layer control and fresh evaluation are still needed to estimate any size advantage. No adoption or extension.

[PROTOCOL.md](reports/scratch197-2026-12-31/PROTOCOL.md) · [study_scratch.py](fastcycle/study_scratch.py) · [scratch_data.py](fastcycle/scratch_data.py) · [scratch_launch.py](fastcycle/scratch_launch.py) · [scratch_worker.py](fastcycle/scratch_worker.py) · [preparation.json](reports/scratch197-2026-12-31/preparation.json) · [REPORT.md](reports/scratch197-2026-12-31/REPORT.md) · [training.json](reports/scratch197-2026-12-31/training.json)

## depth-loss

**How close were the two scratch decoders at about 52 million training tokens?**

2027-01-01 08:47 · diagnostic · completed · post-hoc

**Method**

Recalculate equal-source development answer loss on 31 shared sources from the original journals. Interpolate the September 98M curve linearly between 44.19M and 55.20M tokens at the last measured 197M point.

**Result**

At 52,037,463 tokens, 197M measured 1.6371 nats and the 98M estimate was 1.6440. The batches contained 16,997 and 19,915 answer tokens respectively. No paired accuracy result.

**Decision and limits**

The curves are close. Different examples, sparse measurements and one training seed preclude a size ranking. Retain the default.

[REPORT.md](reports/depth-loss-2027-01-01/REPORT.md) · [loss.json](reports/depth-loss-2027-01-01/loss.json) · [REPORT.md](reports/scratch197-2026-12-31/REPORT.md) · [REPORT.md](reports/fresh47-2026-09-18/REPORT.md)

## hundred

**Does continuing the scratch 197M decoder to 100 million tokens improve its fixed development answer loss?**

2027-01-01 09:41:54–15:37:58 · training · completed · prospective

**Method**

Restore the verified step 28,834 with AdamW and sampler state. Stop at the first whole update reaching 100M. Check cumulative exposure against a frozen CPU replay and use the paired benchmark for endpoint loss. One 16-hour maximum window.

**Result**

Added 25,857 updates and 47,285,318 tokens. The first crossing was 100,001,612 at step 54,691. CPU replay matched. The last interim development loss was 1.48195 at 96.47M. Charge ended at 61%. The paired endpoint measured 1.50127, down from 1.63708 in round one.

**Decision and limits**

Use the verified chronological checkpoint for the paired benchmark. Keep the parent and default unchanged.

[PROTOCOL.md](reports/hundred-2027-01-01/PROTOCOL.md) · [study_hundred.py](fastcycle/study_hundred.py) · [hundred_worker.py](fastcycle/hundred_worker.py) · [preparation.json](reports/hundred-2027-01-01/preparation.json) · [REPORT.md](reports/hundred-2027-01-01/REPORT.md) · [training.json](reports/hundred-2027-01-01/training.json) · [REPORT.md](reports/matched-2027-01-01/REPORT.md)

## matched

**Does the 197M decoder answer more fresh four-choice questions than the 98M decoder at 100 million training tokens?**

2027-01-01 15:40:37–15:45:16 · external · completed · prospective

**Method**

One locked MMLU subset from unused subjects. Compare mean answer log probability ranking, greedy generation and identical development loss batches. Grade after both journals are sealed. Paired stratified bootstrap, one-hour execution cap.

**Result**

On 1,468 fresh questions, 197M versus 98M ranked 377 versus 374 correctly (+0.20 pp, paired 95% interval −2.38 to +2.73) and generated 186 versus 183 correct (+0.20 pp, −1.84 to +2.18). Mean development answer loss was 1.50127 versus 1.48668 on identical batches.

**Decision and limits**

The larger model missed the advantage criterion and took 1.86 times as long for combined prediction. Keep the existing default. Retire the entire panel.

[PROTOCOL.md](reports/matched-2027-01-01/PROTOCOL.md) · [study_matched.py](fastcycle/study_matched.py) · [matched_panel.py](fastcycle/matched_panel.py) · [matched_worker.py](fastcycle/matched_worker.py) · [preparation.json](reports/matched-2027-01-01/preparation.json) · [REPORT.md](reports/matched-2027-01-01/REPORT.md) · [aggregate.json](reports/matched-2027-01-01/aggregate.json) · [retired_matched.py](fastcycle/retired_matched.py)

## clues

**Can complementary natural questions and balanced answer loss improve new-clue recall on the September 98M decoder?**

2027-01-01 18:37:28–18:42:34 · recall · completed · prospective

**Method**

Compare repetition, varied questions, complementary clues and first-token plus EOS weighting over three seeds. Hold answer exposures fixed. Seal 13 journals, check untouched development groups and bootstrap paired answers. One 30-minute cap.

**Result**

Twelve fits, 6,144 updates and 6,656 generations in 306 seconds. Mean reserved hits per 128 were 27.7 repeat, 39.3 varied, 38.3 curated and 35.3 balanced. Balanced gained 5.99 pp versus repeat (95% interval +0.26 to +11.98) but lost 8.33 anchor hits. All adapters scored 0/128 on separate TriviaQA versus 2 for the parent.

**Decision and limits**

Missed anchor retention. Keep the September default and retire 768 groups. Test mixing unrelated examples to address practiced answers appearing on unrelated questions.

[PROTOCOL.md](reports/clues-2027-01-01/PROTOCOL.md) · [study_clues.py](fastcycle/study_clues.py) · [clues_data.py](fastcycle/clues_data.py) · [clues_worker.py](fastcycle/clues_worker.py) · [preparation.json](reports/clues-2027-01-01/preparation.json) · [retired_clues.py](fastcycle/retired_clues.py) · [REPORT.md](reports/clues-2027-01-01/REPORT.md) · [aggregate.json](reports/clues-2027-01-01/aggregate.json)

## interleave

**Can unrelated training questions reduce misplaced answers while preserving recall on the 98M decoder?**

2027-01-01 18:46:59–18:50:25 · recall · completed · prospective

**Method**

Compare identical batches with or without supervision on 3,072 unrelated examples. Three paired seeds, 96 practiced answers and 256 separate development groups. One 30-minute window and a paired bootstrap over questions.

**Result**

In 206 seconds six fits completed 4,608 updates and seven endpoints generated 3,808 answers. Mixed supervision reduced wrong answer reuse on 256 development questions by 26.43 pp (95% interval −32.17 to −20.31). Reserved recall fell from 34 to 16 of 96 on average. Each mixed fit scored 1/256 on development versus 3 for the parent.

**Decision and limits**

Failed all three recall checks and development retention. Keep the September decoder. Retire the 3,616 groups. Separate background and target weighting in any future study.

[PROTOCOL.md](reports/interleave-2027-01-01/PROTOCOL.md) · [study_interleave.py](fastcycle/study_interleave.py) · [interleave_data.py](fastcycle/interleave_data.py) · [interleave_worker.py](fastcycle/interleave_worker.py) · [preparation.json](reports/interleave-2027-01-01/preparation.json) · [retired_interleave.py](fastcycle/retired_interleave.py) · [REPORT.md](reports/interleave-2027-01-01/REPORT.md) · [aggregate.json](reports/interleave-2027-01-01/aggregate.json)

## tandem

**Can equal GPU time improve the 98M shared ranker while a 351M model learns from scratch?**

2027-01-01 20:50:37–22:17:39 · training · completed · prospective

**Method**

One supervised worker alternates synchronized updates, targeting 1,800 active seconds per track within two hours. Compare initial and final development loss and paired dual-order ranking with fresh groups. No Qwen claim.

**Result**

98M moved from 103 to 111 of 356 (+2.25 pp, paired 95% interval −2.53 to +7.30). Random-start 351M moved from 72 to 82 (+2.81 pp, −2.81 to +8.71). Macro answer loss fell from 1.667 to 1.445 and 9.872 to 3.537 respectively. Training shares were 49.9994% and 50.0006%.

**Decision and limits**

Keep the default. The 98M gain is inconclusive. The 351M checkpoint qualifies for further training on the loss criterion. No size or Qwen parity claim. Retire the 356 questions.

[PROTOCOL.md](reports/tandem-2027-01-01/PROTOCOL.md) · [tandem_data.py](fastcycle/tandem_data.py) · [study_tandem.py](fastcycle/study_tandem.py) · [tandem_worker.py](fastcycle/tandem_worker.py) · [preparation.json](reports/tandem-2027-01-01/preparation.json) · [REPORT.md](reports/tandem-2027-01-01/REPORT.md) · [aggregate.json](reports/tandem-2027-01-01/aggregate.json)

## rival

**Can training on the strongest rival improve 98M pooled ranking while 351M continues learning?**

2027-01-02 01:27:32–02:11:13 · training · completed · prospective

**Method**

Give each track 900 synchronized training seconds within 4,200 seconds. Restart from the original joint parent for 98M, restore the 351M optimizer and both RNGs, and score a fresh paired panel after sealing.

**Result**

98M moved from 99 to 94 of 302 (−1.66 pp, paired 95% interval −6.62 to +3.31). The 351M continuation moved from 63 to 79 (+5.30 pp, −0.99 to +11.59). Macro answer losses fell from 1.667 to 1.468 and 3.537 to 3.347. Shares were 50.0026% and 49.9974%.

**Decision and limits**

Do not advance the 98M update. The 351M endpoint at 5,265,894 cumulative tokens qualifies for further training under the loss rule. Neither accuracy change is conclusive. Retire the 302 groups. No Qwen comparison.

[PROTOCOL.md](reports/rival-2027-01-02/PROTOCOL.md) · [study_rival.py](fastcycle/study_rival.py) · [rival_worker.py](fastcycle/rival_worker.py) · [PREFLIGHT.md](reports/rival-2027-01-02/PREFLIGHT.md) · [preparation.json](reports/rival-2027-01-02/preparation.json) · [REPORT.md](reports/rival-2027-01-02/REPORT.md) · [aggregate.json](reports/rival-2027-01-02/aggregate.json)

## blank

**Can penalizing confident guesses from options alone improve 98M question use while 351M continues learning?**

2027-01-02 04:28:44–05:00:56 · training · completed · prospective

**Method**

Give each track 600 synchronized training seconds inside 3,000 seconds. Pair full and empty stems on the original 98M joint parent. Restore 351M from rival and measure both views on fresh groups.

**Result**

98M moved from 138 to 127 of 384 (−2.86 pp, paired 95% interval −7.55 to +1.82). Its empty-view maximum probability fell from 30.85% to 24.72% while empty hits rose from 97 to 119. 351M moved from 85 to 94 (+2.34 pp, −3.65 to +8.33) versus 112 final empty hits. Training shares were 49.9919% and 50.0081%.

**Decision and limits**

Do not advance the 98M update. The 351M diagnostic loss fell 2.496%, qualifying checkpoint 3,866 for further training. Neither accuracy change is conclusive. Retire the 384 groups. No Qwen comparison.

[PROTOCOL.md](reports/blank-2027-01-02/PROTOCOL.md) · [study_blank.py](fastcycle/study_blank.py) · [paired_stage.py](fastcycle/paired_stage.py) · [blank_worker.py](fastcycle/blank_worker.py) · [preparation.json](reports/blank-2027-01-02/preparation.json) · [REPORT.md](reports/blank-2027-01-02/REPORT.md) · [aggregate.json](reports/blank-2027-01-02/aggregate.json)

## switch

**Can matching four questions to four shared answers improve natural choice accuracy for 98M?**

2027-01-02 07:27:15–08:00:54 · training · completed · prospective

**Method**

Alternate language, natural choice and bidirectional matching on the original joint parent. Continue 351M from blank. Allocate 600 synchronized seconds each within 3,000 seconds and seal both views of 256 fresh items.

**Result**

98M moved from 67 to 70 of 256 (+1.17 pp, paired 95% interval −5.08 to +7.42), with 73 final hits from options alone. 351M moved from 77 to 62 (−5.86 pp, −13.28 to +1.56), with 77 final empty hits. Training shares were 49.9981% and 50.0019%.

**Decision and limits**

Keep the 98M joint parent. Neither accuracy change is conclusive. The 351M diagnostic loss fell 2.0156%, qualifying step 4,572 for more research. Retire the 256 groups. Test dependence on supplied evidence next. No Qwen comparison or adoption.

[PROTOCOL.md](reports/switch-2027-01-02/PROTOCOL.md) · [study_switch.py](fastcycle/study_switch.py) · [quartets.py](fastcycle/quartets.py) · [switch_worker.py](fastcycle/switch_worker.py) · [retired_switch.py](fastcycle/retired_switch.py) · [preparation.json](reports/switch-2027-01-02/preparation.json) · [REPORT.md](reports/switch-2027-01-02/REPORT.md) · [aggregate.json](reports/switch-2027-01-02/aggregate.json)

## passage

**Can matching four answers within one passage improve natural ranking as training increases?**

2027-01-02 08:17:06–09:46:02 · training · completed · prospective

**Method**

Give the original 98M joint parent and continued 351M 1,850 synchronized seconds each within two hours. Train 98M on same-passage matches. Seal predictions at 600, 1,200 and 1,850 seconds on one fresh 256-group panel.

**Result**

98M scored 89, 72, 72 and 70 of 256 (final change −7.42 pp, paired 95% interval −13.67 to −1.17). 351M scored 61, 55, 70 and 58 (−1.17 pp, −7.81 to +5.47). Training covered 16,214,274 counted tokens with 49.9936% and 50.0064% of active time.

**Decision and limits**

Reject 98M passage matching. Its lower language loss concealed a ranking regression. The 351M loss fell 8.07%, qualifying step 6,778 for further research. Retire the 256 groups. Preserve the default. No Qwen comparison.

[PROTOCOL.md](reports/passage-2027-01-02/PROTOCOL.md) · [study_passage.py](fastcycle/study_passage.py) · [passage_data.py](fastcycle/passage_data.py) · [horizons.py](fastcycle/horizons.py) · [horizon_data.py](fastcycle/horizon_data.py) · [passage_worker.py](fastcycle/passage_worker.py) · [retired_passage.py](fastcycle/retired_passage.py) · [preparation.json](reports/passage-2027-01-02/preparation.json) · [REPORT.md](reports/passage-2027-01-02/REPORT.md) · [aggregate.json](reports/passage-2027-01-02/aggregate.json)

## train-precision

**Can a BF16 backbone improve synchronized throughput for both sizes without a short-run ranking collapse?**

2027-01-02 09:54:37–10:00:36 · engineering · completed · prospective

**Method**

Allocate 60 synchronized seconds to each precision and model size within 900 seconds. Compare identical batch prefixes after warmup and seal FP32 evaluation on 96 fresh groups after 32 updates.

**Result**

BF16 gained 7.30% matched training throughput on 98M and 4.56% on 351M over FP32. After 32 updates both 98M replicas scored 23/96. The 351M scores were 20/96 FP32 and 18/96 BF16, with 20 disagreements. CPU replay verified 671 batch hashes.

**Decision and limits**

Neither size reached 10% speedup. Keep FP32, retain no replicas and retire all 96 fresh groups. The short comparison cannot establish equivalent quality.

[PROTOCOL.md](reports/precision-2027-01-02/PROTOCOL.md) · [study_precision.py](fastcycle/study_precision.py) · [precision_worker.py](fastcycle/precision_worker.py) · [mixed_step.py](fastcycle/mixed_step.py) · [retired_precision.py](fastcycle/retired_precision.py) · [preparation.json](reports/precision-2027-01-02/preparation.json) · [REPORT.md](reports/precision-2027-01-02/REPORT.md) · [aggregate.json](reports/precision-2027-01-02/aggregate.json)

## retention

**Can a frozen joint teacher preserve natural answer selection while 98M learns from mistakes?**

2027-01-02 10:20:17–10:57:10 · training · interrupted · prospective

**Method**

Train on natural questions with stronger teacher weight on correct training predictions. Continue 351M from passage. Give each size 1,850 synchronized seconds within two hours and seal three training horizons on 224 fresh groups.

**Result**

Sleep left PowerWatch 137.77 seconds stale at shutdown. CPU replay verified 2,668 new 98M steps and 821 new 351M steps, 5,384,468 counted tokens in total, with 773.40 and 773.11 active seconds respectively. Neither reached 1,850 seconds. No grading on the 224 groups.

**Decision and limits**

Close permanently. Leave blind probes ungraded and retire all 224 groups. Preserve the joint and passage parents. No endpoint, adoption or Qwen comparison.

[PROTOCOL.md](reports/retention-2027-01-02/PROTOCOL.md) · [study_retention.py](fastcycle/study_retention.py) · [retention_worker.py](fastcycle/retention_worker.py) · [quota_panel.py](fastcycle/quota_panel.py) · [retired_retention.py](fastcycle/retired_retention.py) · [preparation.json](reports/retention-2027-01-02/preparation.json) · [REPORT.md](reports/retention-2027-01-02/REPORT.md) · [aggregate.json](reports/retention-2027-01-02/aggregate.json)

## conditional

**Can training on the gain over answer-only logits improve full-question AQuA-RAT ranking?**

2027-01-02 12:19:33–12:28:08 · training · interrupted · prospective

**Method**

Alternate language updates and math choice supervision on the original joint parent. Compare full and empty inputs on 320 fresh groups. Continue 351M from passage. Give each 600 synchronized seconds within 2,700 seconds.

**Result**

Mains power was lost after 515.233 seconds. CPU replay verified 615 new 98M and 171 new 351M steps, 1,078,230 counted tokens and 141.10 and 142.01 active seconds respectively. Only the first ten updates per track were saved. Zero of 320 questions graded.

**Decision and limits**

Preserve STOP. No retry, extension, adoption or partial scoring. Retire all 320 groups. Keep the original joint and passage parents. The math objective remains unassessed.

[PROTOCOL.md](reports/conditional-2027-01-02/PROTOCOL.md) · [study_conditional.py](fastcycle/study_conditional.py) · [conditional_worker.py](fastcycle/conditional_worker.py) · [retired_conditional.py](fastcycle/retired_conditional.py) · [preparation.json](reports/conditional-2027-01-02/preparation.json) · [REPORT.md](reports/conditional-2027-01-02/REPORT.md) · [aggregate.json](reports/conditional-2027-01-02/aggregate.json)
