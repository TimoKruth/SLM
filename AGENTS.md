# Current project instructions

## Mandatory experiment log

- Follow [the registration procedure](DEVELOPMENT.md#experiment-log) for
  every new research experiment, including diagnostics, performance
  comparisons, failed attempts, interrupted runs and abandoned plans.
  Edit `research/experiments.json` and regenerate `EXPERIMENTS.md`.
- Before training, inference or a measured performance experiment, commit
  the planned entry and protocol. Check registration with
  `python3 -S -m tools.experiment_log --ready ID`. Authorization, time
  budget, frozen inputs and resource checks remain separate. Do not edit
  frozen launchers or protocols to add logging.
- At each material change and before handing off, update status. On
  closure record actual timing, all arms and denominators, limitations,
  deviations, decision and dated links to public evidence. Keep failures
  and negative results. Label exploratory analyses as post-hoc. Assign
  new IDs to independent attempts. Never overwrite an earlier outcome.
- Run `make check-log` and, on the research workstation,
  `python3 -S -m tools.experiment_log --local`. Commit the updated
  log and safe aggregate evidence together. Never publish private records
  or unpack retired results into the tree.

## Conditional math interruption — 2 January 2027

- [Conditional](reports/conditional-2027-01-02/REPORT.md) stopped on loss
  of mains power. Keep STOP, leave all answers ungraded and never resume
  either partial save. Retain the joint 98M and passage 351M step 6,778
  with AdamW and both random states as research parents.
- For future independent panels use `fastcycle.retired_conditional.exclusions()`
  and `fastcycle.retired_matched.exclusions()` on every sibling. This
  supersedes earlier inventory references and includes retention, tandem,
  practice and the three diagnostic cohorts. Keep specialist exclusions.
  All 320 additional math groups are retired. Recheck AC, battery trend,
  thermal and memory conditions and the lease before new work.

## Retention interruption — 2 January 2027

- [Retention](reports/retention-2027-01-02/REPORT.md) closed after sleep
  interrupted PowerWatch. Preserve STOP. Never restart, grade the blind
  probes or use these partial saves as parents. All 224 groups are retired.
  Keep the original joint 98M and passage 351M step 6,778 with both RNGs
  and AdamW for independent work.
- Use `fastcycle.retired_retention.exclusions()` plus
  `fastcycle.retired_matched.exclusions()` on every sibling. This supersedes
  the earlier inventory references below and includes precision and tandem.
  Keep diagnostic and practice cohorts protected.

## Passage and training precision — 2 January 2027

- The [passage study](reports/passage-2027-01-02/REPORT.md) rejected
  the 98M update. Preserve the joint parent and the default. The 351M
  endpoint at step 6,778 qualified for further planned research with
  both RNGs and AdamW. Never substitute an intermediate measurement.
- The [precision trial](reports/precision-2027-01-02/REPORT.md) missed
  its speed threshold. Keep FP32. The replicas are disposable.
- For new panels combine `fastcycle.retired_precision.exclusions()`
  (including passage, switch and older inventories) with
  `fastcycle.retired_matched.exclusions()`. Retain all sibling, diagnostic,
  practice and specialist exclusions. Run `python3 -S -m tools.remaining_groups`
  before attempting a new draw from the same natural question frame.
  There are too few groups left for another 64 per source.

## Empty-stem experiment — 2 January 2027

- The [empty-stem experiment](reports/blank-2027-01-02/REPORT.md)
  completed. Preserve all prior runs and the default. Only 351M qualified
  for further planned training, at cumulative step 3,866.
- Use `fastcycle.retired_blank.exclusions()` plus
  `fastcycle.retired_matched.exclusions()` for new independent draws.
  This includes rival, tandem and the earlier internal, practice and
  diagnostic exclusions. Block all siblings before sampling and retain
  the failed specialist exclusions. See [operations](OPERATIONS.md#empty-stem-controls).

## Ranking and diagnostic exclusions — 2 January 2027

- The [rival study](reports/rival-2027-01-02/REPORT.md) completed. Keep
  the default. Only 351M qualified for additional planned training.
  Its cumulative step is 3,162. Preserve both prior runs.
- For independent draws use `fastcycle.retired_rival.exclusions()` plus
  `fastcycle.retired_matched.exclusions()`. Apply the internal, practice,
  passage and choice-stem protections across siblings. These include both
  ranking panels and three seed-991 diagnostic cohorts. See
  [operations](OPERATIONS.md#pooled-choice-ranking-and-continuation).
  Keep older helpers and plans unchanged for replay.

## January training exclusions — 1 January 2027

- The [mixed supervision study](reports/interleave-2027-01-01/PROTOCOL.md)
  adds 3,616 groups. For new draws use
  `fastcycle.retired_interleave.exclusions()` in place of
  `fastcycle.retired_clues.exclusions()`. It covers both January
  inventories and the December internal and practice exclusions.
  Apply `retired_matched` separately. Preserve prior helpers and journals.

## Natural-clue exclusions — 1 January 2027

- Preserve all 768 groups in the [98M natural-clue draw](reports/clues-2027-01-01/PROTOCOL.md).
  They include unused training candidates and separate development controls.
  The historical `fastcycle.retired_clues.exclusions()` covers both
  internal and practiced questions. This includes the December panels.
  Keep `retired_matched` for external overlap and retain the other split
  and specialist exclusions. Follow the [combined procedure](OPERATIONS.md#excluding-practiced-facts).
  Keep older helpers unchanged for replay.

## Matched 100M benchmark — 1 January 2027

- The [197M continuation](reports/hundred-2027-01-01/REPORT.md) and
  [paired benchmark](reports/matched-2027-01-01/REPORT.md) completed.
  Preserve the 100M endpoints and first-round checkpoint. Keep the
  September default. No automatic continuation, adoption or replay of inference.
- Retire all 1,468 new external questions from future training,
  selection, tuning and testing. For new draws use
  `fastcycle.retired_matched.exclusions()` in place of
  `fastcycle.retired_external.exclusions()`. It covers all three
  external panels using only request text. Keep the internal, practice
  and failed specialist exclusions too. Historical frozen helpers stay
  unchanged for replay.

## Practice cohorts and choice alignment — 31 December 2026

- The [position attempt](reports/position-2026-12-31/REPORT.md)
  closed at its 19:14:51 deadline during a battery rest on AC.
  Leave STOP in place. All 32 fits are saved, but only 27,648 of
  36,864 output sequences. Keep both cohorts ungraded. The separate
  [packing comparison](reports/packing-2026-12-31/REPORT.md) never
  started. Neither attempt supports a quality or speed conclusion.
- [Field weighting](reports/weighting-2026-12-31/REPORT.md) and
  [similar distractors](reports/neighbors-2026-12-31/REPORT.md)
  met the narrow practice criteria on six paired seeds each. Omitted
  facts scored zero, and length stops increased. Never use these
  results as an independent benchmark. Preserve the two private
  192-record cohorts under `runs/author-pairs-2026-12-31/` and
  `runs/neighbors-2026-12-31/`. Exclude both cohorts, groups, question
  variants and paired prompts from independent studies.
- For a new independent draw, apply
  `fastcycle.retired_practice.exclusions().blocked_groups(rows)`
  to the complete candidate frame before sampling. The
  [procedure](OPERATIONS.md#excluding-practiced-facts) also covers
  acquisition and the relation edits. Retain all other exclusions.
- [Token alignment](reports/interaction-2026-12-31/REPORT.md)
  scored 362 versus 363 of 723 on development. Keep the existing
  shared choice path and September default. No restart or adoption.
- Use `make check-evidence` to validate the public aggregates and
  execution windows. Private paired replay also reconstructs marker
  probabilities from the two saved embedding rows and each projection.

## Selector scaling — 31 December 2026

- The [six-seed comparison](reports/scale-2026-12-31/REPORT.md)
  finished at 16:57:53. All 24 heads and the private output journal
  are frozen. Scaling passed the routing rule on practiced questions.
  All omitted conditions scored zero. Keep both halves development-only.
  The cache check covered 12 of 144 batches with 24 heads per batch.
  No general inference speed claim, automatic adoption or restart.

## Second external draw — 31 December 2026

- The completed [support comparison](reports/support-2026-12-31/REPORT.md)
  scored 259 versus 254. Both intervals included zero. It reserved 923 questions across 12 other MMLU subjects. They are
  permanently retired from training, selection, tuning and further
  tests. Do not score these questions again. For future
  exclusions use `fastcycle.retired_external.exclusions()`, which
  retains the first 768 and adds these 923 from private question text
  alone. Never inspect key or response files for exclusion planning.
  Preserve the existing exclusion helpers for historical replay.
- The completed [author-pair study](reports/author-pairs-2026-12-31/REPORT.md)
  used 192 additional practiced training records. Exclude these and
  their paired forms from independent testing. The private cohort
  lives under `runs/author-pairs-2026-12-31/`.
- [Prompt readouts](reports/readout-2026-12-31/REPORT.md) and
  [choice residuals](reports/context-choice-2026-12-31/REPORT.md)
  missed their advancement gates. Retain all original baselines.

## Daytime experiments — 31 December 2026

- The [capped lexical study](reports/lexical-2026-12-31/REPORT.md)
  failed its large-option safeguard. Use the corrected
  `fastcycle.bounded_pool` for new sampling. Retain the historical
  sampler, frozen lists and their [audit](reports/lexical-2026-12-31/RESERVOIR.md).
- The [specialist comparison](reports/specialists-2026-12-31/REPORT.md)
  failed before training. Preserve STOP. The failed draw has no saved
  identifiers. Exclude the remaining two- and three-option population
  in that sampling frame from independent tests. Check source and
  group ceilings before future draws. A quota check alone cannot
  establish eligibility or independence.
- The [CPU binding run](reports/binding-cpu-2026-12-31/REPORT.md) and
  [closed-set memory](reports/memory-2026-12-31/REPORT.md) are complete.
  Both failed their advancement rules. Preserve all 192 spent facts
  and their variants as development-only. Perfect word-based lookup on
  rephrased facts did not survive the relation sensitivity check.
  Do not treat memory results as unassisted generation.
- The CPU reserve is specific to opt-in workers. Read the
  [operating guide](OPERATIONS.md#cpu-campaigns-on-the-65-w-supply)
  before interpreting the monitor. Existing starts are single-use.
  No automatic restarts, budget extensions, model adoption or Qwen run.

## Overnight work — 31 December 2026

- The [binding study](reports/binding-2026-12-30/REPORT.md) was closed
  **unstarted** at 04:30 CET. Preserve the plan and STOP under
  `runs/binding-2026-12-30/` and its 240 frozen inputs. No adapters or
  evaluation results exist from this attempt. Any new attempt needs a
  new registration, directory, cutoff and budget.
- For the 65 W supply, inspect battery flow and level even on AC.
  [Battery monitoring](OPERATIONS.md#battery-aware-experiments) describes
  the minute reader and opt-in pacing. Other workers retain their
  original controls. No overnight authorization continues after 06:00 CET.
- The [choice review](reports/choice-audit-2026-12-30/PAIRS.md) is a
  post-hoc development diagnostic. Keep score gaps out of probability
  claims and leave default answers unchanged.

## Factual acquisition — 30 December 2026

- The campaign in `runs/acquisition-2026-12-30/` finished at 22:01 CET.
  Preserve the 234 frozen inputs and all 16 adapters. Keep the 192
  original-training questions in `runs/acquisition-input-2026-12-30/facts.json`
  out of future independent evaluations. Both halves are spent. Treat
  held-out formulations as recall probes only.
- Spacing improved the observed counts in all four comparisons. None
  of the adapters solved any of the 30 separate factual development
  questions. Keep the September default. No restart, extension, Qwen
  run or adoption. See `reports/acquisition-2026-12-30/REPORT.md` and
  the replay instructions in `OPERATIONS.md`.

## Learning and internal evaluation — 30 December 2026

- The additional 997-group comparison is complete and retired. Exclude all
  four internal panels, their groups, normalized prompts and recognized
  passage bodies from future training, selection and testing. For new
  draws use `fastcycle.retired_panels.exclusions()` and retain the original
  train and confirmation split checks. The new private request file is
  `runs/evening-2026-12-30/requests.json`, plain strings without a suffix.
  Never open scoring keys or predictions for exclusion planning.
- The two-Raw mean scored 399/997 versus 396/997 for the shared start.
  No clear accuracy gain. Keep the September default and preserve all
  frozen inputs, including source manifests and private batches.
  The data, ordering and recall experiments are development diagnostics.
  Changed prompts on exposed facts measure memorization. They are never
  independent test data. No automatic retry, adoption or extension.
  See `reports/learning-2026-12-30/PANEL.md` and `OPERATIONS.md`.

- Both Filter fits finished at 20:45:41 CET or earlier. The extra Raw
  curriculum plan missed its 20:45 start cutoff and remains unstarted.
  Its preparation is not a training result or a future authorization.
  Keep all reports and input snapshots immutable for verification.

## Three training comparisons — 30 December 2026

- The six 98M fits in `runs/ablation-2026-12-30/` are complete.
  The two saved margin controls came from the previous 98M fits.
  Freezing preserved the most accuracy, with no gain over the shared
  start on either seed. The 1,021 questions remain development only.
  No adoption, restart or extension. Keep the inputs and prior controls
  intact for replay. See `reports/ablation-2026-12-30/REPORT.md` and
  the verification commands in `OPERATIONS.md`.

## Longer 197M campaign — 30 December 2026

- The four matched fits and five external evaluations are complete.
  Neither seed established a size advantage. Keep the September default
  and original shared experiment unchanged. No restart or extension.
- Retire all 768 external questions permanently from training, tuning,
  selection and further tests. Use only the private question text from
  `runs/long197-input-2026-12-30/external/requests.json` for exclusions.
  Keep the draw, labels, outputs and weights private. Preserve the frozen
  inputs for read-only replay. See `reports/long197-2026-12-30/REPORT.md`
  and `OPERATIONS.md`.

## Six-phase comparison — 30 December 2026

- The additional 216-group panel is reserved for its one locked comparison
  and retired thereafter. Keep all groups, normalized prompts and known
  passage bodies from all three December replication panels out of future
  selection, training and tests. For exclusions, use question strings from
  `runs/slm-gap-2026-12-30/requests.json` with the fixed suffix removed.
  Never reuse the keys or predictions for that purpose.
- Keep the 12/26/48-layer experiments development-only. No adoption,
  extension, replay of inference or automatic restart. Preserve the frozen
  programs and all private inputs. See `reports/gap-2026-12-30/PROTOCOL.md`
  and the read-only verification commands in `OPERATIONS.md`.

## Internal replication — 30 December 2026

- The six-arm, 464-question internal replication is complete and spent.
  Keep all its groups out of optimization, model selection, prompt tuning
  and subsequent testing. Keep all keys, draws and predictions private.
  The aggregate audit can be reproduced without inference. See
  `reports/overnight-2026-12-30/REPORT.md` and `OPERATIONS.md`.
- Only the FP32 shared model participated alongside September and Qwen
  on that panel. A second 816-group internal check of the short-answer
  and option adapters is also spent. Exclude both panels and their groups
  from all future tuning and testing. See
  `reports/overnight-2026-12-30/ADAPTER-NOTES.md`. These targeted results
  cannot be compared directly to the broader Qwen panel.
  No automatic adoption or restart. The September default is unchanged.

## Transfer evaluation — 29 December 2026

- The December pilot is retired as an optimization target. Exclude all 52
  pilot items from development comparisons. The 43 scored examples remain
  historical evidence. Use the 1,021 scored nonpilot tasks returned by
  `fastcycle.study_exam.development()` for development diagnostics.
- The September confirmation and December synthetic challenge are spent.
  Keep them out of training, prompt selection and checkpoint selection.
  A new seed on the same templates does not restore independence.
- For a new transfer claim, freeze training and inference policies, use a
  fresh independent panel and withhold grading until all arms finish.
  Preserve group boundaries and disclose any reuse of facts or formats.
  Keep all challenge seeds, keys and per-item responses private.
- See `reports/transfer-2026-12-29/` and the read-only replay instructions
  in `OPERATIONS.md`. These studies confer no standing authorization to
  load models, repeat inference, train, extend a budget or adopt weights.

## Evaluation maintenance — 6 October 2026

- General project improvement work hardened the isolated `benchmark_eval/` runner:
  cancellation is serialized with backend startup, task deadlines use monotonic
  and wall clocks, completed responses are synchronized before progress advances,
  and cleanup/reporting failures preserve terminal state and the original error.
  New plans retain per-source selected counts, including unreached sources.
- Read-only snapshot check: `.venv/bin/python -m benchmark_eval.inspect --run ...`.
  It reports stale inputs and prior-run markers; it does not authorize a start or
  check live resources. Ollama blob hashing is optional for inspection and remains
  mandatory at actual start.
- Refreshed CPU-only development plans for all five SLM/Qwen profiles are indexed
  in `plans/evaluation-maintenance-2026-10-06/`. All 1,269 tasks pass preparation.
  Earlier plan snapshots are preserved but stale after the code changes. No
  campaign inference, training, retry, extension or model adoption was started.
  All 337 + 51 historical frozen input hashes were reverified unchanged.
- Routine pytest runs now select CPU and skip two private corpus checks unless
  `--with-local-data` is supplied. See `DEVELOPMENT.md`. Tiny synthetic numerical
  tests and mocked backend tests are not model-quality evidence.

## Evaluation settings implementation — 21 September 2026

- User subsequently answered “Yes” to distinct reasoning/non-reasoning Qwen references. Added `qwen36-reasoning.json` and `qwen38-reasoning.json`: thinking enabled, 65,536 context, 32,768 shared thinking/answer generation allowance, temperature 0.6, 7,200-second task cap. These are local experimental budgets, not verified model maxima. Existing non-reasoning profiles and the SLM are unchanged. Separate thinking text is never graded as the answer. CPU preparation only; evidence `plans/evaluation-settings-2026-09-21/reasoning-preparation.json`, 55 CPU tests passed. Whole-run budget and explicit start still required; no inference or training started.

- User requested evaluation and implementation of settings suitable for Artificial Analysis-style benchmarking. New code/profiles: `benchmark_eval/`; assessment/limits: `BENCHMARK_SETTINGS.md`. This authorizes implementation/preparation, not a new long-running inference/training campaign.
- Standard Qwen profiles: 32,768 context / 16,384 maximum output tokens; optional long-context profiles 262,144 context (local metadata ceiling, not runtime memory-validated). Temperature 0, thinking disabled, 3,600-second task cap; explicit whole-run budget required. Existing SLM: immutable 1,024 context, output uses remaining space, 247–1,006 tokens on prepared development tasks. No inference-only context extension.
- Separate launcher `python -m benchmark_eval.launch` registers the module in memory with existing light monitoring; required because `run_slm.py` and numerical/scorer/monitoring files are frozen historical inputs. Shared GPU lease, mains/PowerWatch admission, owned-server cancellation, STOP and absolute deadlines retained. Historical 337 + 51 frozen inputs unchanged.
- Preparation only under `runs/eval-settings-2026-09-21-*`; final valid plans/evidence listed in `plans/evaluation-settings-2026-09-21/`. Earlier preparation snapshots may be superseded by implementation changes and must not be started without hash validation. No new model loads, starts, retries or budget extensions were authorized/performed.
- New answer contracts and extraction are a new protocol. Use development for tuning. Partial, truncated, unsupported and externally ungraded results remain explicit. Full Artificial Analysis Intelligence Index, agentic/tool environments and official grading are NOT implemented by this text runner. Never claim official comparability or long-context competence from settings alone.

## Active task and authorization

- The user requested commit/push to `main`, retirement of all previous reports/results, and preparation of a completely new training on the larger benchmark list.
- Current data: `data/v7-benchmarks47-fresh-2026-09-16/`, 47 sources / 13 families, 2,343,583 training examples, fresh train-only tokenizer. All files are independent regular files.
- Current active campaign: `runs/fresh47-97m-2026-09-16/`. Plan: `FRESH_47_TRAINING.md`; committed aggregate preparation evidence under `plans/fresh47-2026-09-16/`.
- User explicitly authorized start with “I want to start it”. **Started 16 September 2026 at 11:08:52 Europe/Berlin**, hard deadline **17 September 2026 at 11:08:52**. Fresh 97,536,768-parameter FP32 training is progressing. Plan SHA256 `6b963b91190e9c7b691b60304d5994b46d5465f27c2c4e00c49ab1e4139c8740`, numerical/controller code `77100d4`; 337 frozen inputs verified. Light monitoring, mains power, GPU lease and PowerWatch active. Details: `FRESH_47_START.md`; local `status.json` is authoritative. No automatic retry, extension or adoption. The historical preparation STOP was renamed `PREPARATION_STOP.txt`; a new `STOP` stops this campaign.
- Mains loss paused this run at 18:46:03. User authorized “resume”; restarted **16 September 19:30:46** from `checkpoint-0088459` (88,459 updates / 161,767,873 tokens), with optimizer/sampler restored. Separate CPU supervisor `fresh47/resume.py` leaves every original frozen input unchanged; GPU children still use `run_slm.py` with light monitoring. Original training cutoff **17 September 09:37:24** and total deadline **11:08:52** remain unchanged; downtime counts against the cap. One-shot local authorization/evidence: `RESUME_2026-09-16*`. No automatic retry or Qwen start.
- **Historical user pause (superseded by the 18 September continuation below):** user requested pause on 16 September; controller/trainer exited at **21:16:37**. Latest complete recoverable checkpoint is `checkpoint-0102904` (102,904 updates / 188,145,730 tokens), including optimizer/sampler. SIGTERM shutdown exceeded the 45-second grace before a new checkpoint; last reported update 102,990 is unsaved and `model/status.json` is stale. Campaign `status.json` is paused, STOP present. Local evidence: `PAUSE_2026-09-16_2116.json`. No automatic restart; original deadline remains unchanged.
- **Current authorized continuation:** after the original deadline expired, the assistant proposed 14h40 additional time including final evaluations; user replied “Resume please”. Resumed **18 September 08:49:16 Europe/Berlin**, restoring checkpoint `checkpoint-0102904`, optimizer and sampler. New fixed budget window: **08:49:00–23:29:00 on 18 September** (52,800 seconds); training cutoff **22:12:30**, 90-second checkpoint reserve, one hour for both final evaluations and 15 minutes reporting. This explicitly approved extension supersedes the expired original deadline; historical timestamps remain recorded. Prior active controller time 33,481.675s plus the new cap totals less than 24 active hours. Any downtime in the new window counts against its fixed deadline. All 337 original frozen inputs unchanged; 50 CPU tests passed; real resumed updates confirmed. Runtime evidence: `RESUME_2026-09-18*`. `fresh47/resume.py` now permits this specifically authorized extension and allows an early-stop training shutdown up to 300 seconds within existing deadlines. No automatic retry, further extension, adoption or Qwen start.
- **18 September evening continuation:** mains loss paused the trainer cleanly at **19:00:12**, saving `checkpoint-0205853` (205,853 updates / 376,527,183 tokens). User requested “continue”; resumed **19:29:35** after mains/resources/lease/checkpoint and all 337 frozen input checks. Existing **22:12:30 training cutoff / 23:29:00 hard deadline** retained; no new budget. Explicit one-shot evidence: `RESUME_2026-09-18_evening*`. Controller now supports continuing the existing extension while preserving its original grant timestamps and cumulative active work; **57 CPU tests passed**.
- **Completed, user-ended final run:** user requested early training stop after observing diminishing development improvements. Final chronological checkpoint `checkpoint-0215720`: **215,720 updates / 394,558,006 tokens**; stopped cleanly **18 September 20:20:23**. Both final evaluations and report completed **20:27:53** within the existing budget: dev **315/1,064 scored correct** from 1,269 tasks; confirmation **300/1,064 (28.2%)** from 1,267 tasks. All 337 frozen inputs unchanged, both suite/model hashes matched, no context overflows. Endpoint timing was user-chosen after development inspection; no best-checkpoint substitution. **No further training, automatic adoption or Qwen start.** Curated report/evidence: `reports/fresh47-2026-09-18/`; local `RESULT.json`/`REPORT.md`, `FINAL_EVAL_2026-09-18*`. Important limits: only 46 held-out sources, small and sometimes label-imbalanced samples; 75 confirmation responses hit the 256-token cap (28/32 MATH); code/SQL/summary functionality/factuality unscored. Qwen was subsequently explicitly started and user-stopped; see the comparison section below.

- A future explicit start must match the frozen plan hash and recheck inputs, mains power, free GPU lease and actual resource conditions. No automatic retry, extension, model adoption, or budget reset. A paused run requires a budget-correct continuation plan.
- Start regular training/evaluation through `.venv/bin/python run_slm.py --run ... --module ...`. `run_defaults.json`: monitoring `light`, 10 warmup steps, 60-second flushes. Only explicit user instruction disables monitoring. Keep PowerWatch active.
- Fresh training initializes model and AdamW randomly/new, with no legacy checkpoint. Preserve frozen inputs once a run starts.

## Stopped Qwen comparison

- **User-stopped 18 September 22:49:18:** instruction “stop it and evaluate what we have so far”. Controller and owned Ollama server/runner exited; STOP present, no restart. First model saved **510/1,267 answers**, covering 16 full source blocks plus MATH 29/32; second model never started. Same-subset frozen-scorer results: Qwen **40/414**, SLM **81/414**; these are **not full-suite scores or a capability ranking**. Qwen hit its output cap on **178/510**; inspected correct explanatory answers were rejected by strict format matching. All 51 frozen inputs and saved scores reverified. Report: `reports/qwen-partial-2026-09-18/REPORT.md`; aggregate evidence alongside it. Local `USER_STOP_2026-09-18.json`, `PARTIAL.json`, `PARTIAL_ANALYSIS.json`, `PARTIAL_REPORT.md`. Controller’s closed-connection error resulted from the requested stop during an in-flight request. No new training/evaluation authorized.

- User explicitly authorized **“Start Qwen once for comparison and note the results”** on 18 September. One-shot comparison started **18 September 20:38:17 Europe/Berlin**, hard deadline **19 September 02:38:17**. Separate six-hour cap; confirmation suite only, one pass for `batiai/qwen3.6-27b:q4` followed by `qwen3.8:27b`, with 2h45 maximum per model. No retries, extensions or adoption.
- Active local run: `runs/qwen-reference-confirmation-2026-09-16/`; authoritative `status.json`, `AUTHORIZATION.json` and `launch.json`. Historical STOP renamed `PREPARATION_STOP.txt`. Plan SHA256 `857c654f0b41069c87527e8b0179650e83e5c8ab555ce294eb308bcac5e87659`.
- Uses isolated worktree `/Users/timokruth/Projekte/SLM-qwen-reference`, branch `codex/qwen-reference`, frozen commit `d228a8f4e39a4ad59efcd8732998e659a74d210f`. Started through that worktree's `run_slm.py` with light monitoring. Dedicated owned Ollama server on `127.0.0.1:11439`, exclusive GPU lease, PowerWatch and mains guard active.
- Both SLM final evaluations/report completed before admission. Baseline is the user-ended final checkpoint `checkpoint-0215720`, 300/1,064 scored confirmation tasks correct. All 1,267 baseline outputs rescore identically. All **51 frozen comparison inputs** and full local model blob hashes verified. **46 CPU tests passed**. First model loaded and passed neutral nonbenchmark smoke with thinking disabled; second model metadata/weights verified but its loading/smoke occur when its phase starts.
- Results are saved locally in `model-0-responses.jsonl`, `model-1-responses.jsonl`, per-model summaries and final `RESULT.json`/`REPORT.md`; failures produce `PARTIAL.json` and STOP. Do not compare/rank partial subsets as full-suite scores. Raw responses and model files must not be committed. See `QWEN_REFERENCE_START.md` and `QWEN_REFERENCE_COMPARISON.md`.

## Legacy archive policy — supersedes historical run instructions

- **Every report, score and run artifact from before the fresh 47-source restart is DEPRECATED.** They are not current baselines or evidence for selecting a new model.
- Old benchmark-list results must be retained **only as ZIP/ZIP64 archives**, never as persistent unpacked files. This includes generated responses, checkpoints, evaluation outputs, diagnostics and old report copies.
- Public curated reports: `archives/deprecated-reports-2026-09-16.zip`. Complete private runs and all historical worktree code/branch commits: `/Users/timokruth/SLM-Sicherungen/2026-09-16-legacy-retired/`. See `archives/README.md`, `archives/legacy-index.json` and `SICHERUNG.md`.
- Verify archive SHA256, every member hash/CRC, and restoration before pruning sources. `tools/retire_legacy_results.py` rechecks the entire source against the verified ZIP before deletion.
- For a requested historical inspection, read members directly from ZIP where possible. If restoration is necessary, use a temporary reference directory and remove the unpacked copy afterward. Never revive an old controller or treat archived start instructions as current authorization.
- Existing Git history is not rewritten. Local historical refs are retained; retired worktrees are represented in the private code/branch ZIP.
- Retired pre-restart controllers and analyses (`study/`, `research/`, `long_study/`, `next_run/`, `random_search/`, most of `experiments/` and `future_eval/`) and their tests were removed from the working tree on 23 September 2026; recover a file with `git show "$(git rev-list -n 1 HEAD -- <path>)^:<path>"` (finds the deleting commit, so it survives rebases and squash merges). Kept: v3/v4 data-lineage scripts (`experiments/collect_wave3.py`, `prepare_broad.py`, `prepare_checks.py`, `audit_broad.py`, `audit_corrected.py`) and modules imported by frozen code (`experiments/continuation_report.py`, `experiments/size_report.py`, `future_eval/metrics.py`). Frozen `run_slm.py`/`slm_perf` still list the removed module names; selecting one now fails with `ModuleNotFoundError`.
- Raw corpus inputs and live `runs/system-resources` monitoring are not old experiment results; preserve them. They must not be uploaded as public results. New 47-source run artifacts may remain unpacked while active.

## Data and evaluation

- Broad capability coverage is the goal; coding is one capability, not the default priority. Sampling gives equal sequence mass to each of 13 families, then each source in a family.
- Source provenance, original training splits, grouping, label handling and context limits are authoritative in the new manifest/audit. Historical SciTail/WIQA converter defects stay fixed.
- No original validation or external test records enter this training. Known ambiguous reference groups are excluded using `fresh47/reference_exclusions.json`.
- Training/dev/confirmation groups and exact prompt-answer pairs are disjoint. This is not a semantic independence guarantee. Some inherited holdout groups were used in historical experiments; the new confirmation is held out from this fresh model, not universally unseen research data.
- All 47 sources contribute training. HotpotQA has no safely separated direct holdout; suites cover 46 sources, with explicit small-source quota deficits. Report these gaps.
- The primary endpoint is the final checkpoint on confirmation, not the best checkpoint chosen afterward. Report source/family metrics, denominators, unscored capabilities, actual tokens/updates and measured resource conditions. Do not compare fresh-tokenizer loss or new suite scores directly to legacy runs.
- Code syntax, SQL text matching and summary lexical metrics are not functional or factual correctness. Do not imply official benchmark coverage from internal proxies.

## Repository workflow

- Commit completed changes promptly. Push only when authorized; the retirement/preparation task includes authorization to push `main`.
- Do not put raw datasets, model weights, generated responses or system-wide process logs in the public repository.
- `read-training-status` remains a project skill. `read-system-resources` is global. Status questions are read-only and do not authorize starting/restarting runs.
