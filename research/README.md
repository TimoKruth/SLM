# What improved in a 98M benchmark-trained model?

[Chronological experiment log](../EXPERIMENTS.md) · [Machine-readable register](experiments.json) · [Registration rules](../DEVELOPMENT.md#experiment-log)

## Testing question use on 2 January 2027

[Training against confident guesses from options alone](../reports/blank-2027-01-02/REPORT.md)
reduced 98M confidence on empty inputs from 30.85% to 24.72%. The model
still answered more questions correctly from the options alone after training
(119 versus 97), and fewer with the question present (127 versus 138).
The 351M continuation scored 94 with the question and 112 without it on
the same 384 groups. Its diagnostic loss fell 2.496%. Neither ranking
change supports a promotion.

## Choice learning on 2 January 2027

[Training against the strongest wrong choice](../reports/rival-2027-01-02/REPORT.md)
moved the 98M parent from 99 to 94 correct on 302 new development questions.
With the same 15 active minutes, the 351M continuation moved from 63 to 79.
Both paired intervals include zero. The larger model reduced its diagnostic
answer loss by 5.38% and qualified for further training. Neither model was
promoted.

## Equal training time on 1 January 2027

[Continuing 98M and starting 351M from scratch](../reports/tandem-2027-01-01/REPORT.md)
gave each model 30 active minutes. On 356 unused development questions
the models went from 103 to 111 and 72 to 82 correct respectively. Both
paired intervals include zero. The larger model saw 3.52 million tokens
and improved its language loss enough to justify further training. Its
choice score remains close to the 78.2 expected under uniform guessing.
Different starting points and objectives limit comparisons by size.

## Factual learning on 1 January 2027

[Using two natural questions per answer](../reports/clues-2027-01-01/REPORT.md)
raised mean recall on a different question about a practiced answer from
27.7 to 39.3 out of 128 versus repetition. Selecting partners by vocabulary
and reweighting answer tokens produced no additional gain. All 12 adapters
scored zero on 128 separate development questions.

[Mixed supervision](../reports/interleave-2027-01-01/REPORT.md) on a fresh
draw reduced wrong answers matching either training pool by 26.43 percentage
points. Recall on reserved questions fell from 34 to 16 out of 96. The
September parent answered 3 of 256 unrelated questions correctly, compared
with 1 for each mixed fit. Keep the September default. The experiments
show how training can change which mistakes the decoder makes without
improving general factual accuracy.

## Findings through 31 December 2026

**The strongest evidence is for choosing and extracting answers.** The
same gains did not appear when the model had to generate the answer freely.
This distinction explains why a better system score can coexist with
limited improvement in factual knowledge or arithmetic.

The [September baseline](../EXPERIMENTS.md#fresh47) was trained from
scratch on the training partitions of 47 benchmark sources. Its primary
confirmation result was 300/1,064 scored answers, with 203 ungraded.
December studies reused those weights and then developed a shared
97,539,072-parameter model with separate heads for choice and span
prediction. Ordinary generation stayed causal. The September checkpoint
remains the default.

### Results worth citing together

| Question and evidence | Matched comparison | What it supports |
| --- | --- | --- |
| [Why did the pilot move from 6 to 20?](../EXPERIMENTS.md#assistance) | On 43 graded items, direct prompting scored 6, question parsing plus ranking 18 and an assisted system 20. Both additional hits came from calculation helpers. | The target was met on a reused pilot with assistance. On [520 new synthetic questions](../EXPERIMENTS.md#paired-transfer), retraining scored 56 versus 57 at baseline. |
| [Did routing hold up?](../reports/overnight-2026-12-30/REPORT.md) | On 464 new internal groups, shared routing scored 197 versus 152 for September likelihood ranking. The paired gain was 9.70 percentage points with a 95% interval of 4.74 to 14.44. The two greedy generators scored 125 versus 128. | The improvement depended on the response method. One training seed limits reproducibility claims. |
| [Did shorter answers help?](../reports/overnight-2026-12-30/ADAPTER-NOTES.md) | On 496 generation items from a separate 816-group panel, correct answers rose from 58 to 69 and length stops fell from 83 to zero. | Strong evidence of shorter replies on this sample. The math subset remained inconclusive. |
| [How far away was Qwen?](../reports/gap-2026-12-30/REPORT.md) | On 216 further groups the short-answer SLM scored 98, assisted SLM 102, Qwen 4 145 and Qwen 3.8 155. Against the short-answer SLM, Qwen 3.8 gained 78 and lost 21. Choices contributed 50 of the 57 net hits. | Option selection still left a large gap. These local runs do not establish an official benchmark ranking. |
| [Did more layers help?](../EXPERIMENTS.md#depth-screen) | The short 197M screen gained nine development hits on both seeds. In the [longer comparison](../EXPERIMENTS.md#long-depth), 197M gained one and lost five versus matched 98M models on 768 external items. | No clear advantage under the longer recipe. The training mix and objective changed between studies, precluding a duration-only interpretation. |
| [Did better training data transfer?](../EXPERIMENTS.md#raw-panel) | After selecting among nine development readouts, the average of two Raw endpoints scored 399 versus 396 on 997 additional groups. The paired interval was −0.90 to +1.51 points. | Length stops disappeared but there was no clear accuracy gain. |
| [Did the model acquire facts?](../EXPERIMENTS.md#acquisition) | Spacing identical batches gained 3–8 of 192 under two wording changes. Two of four paired intervals included zero. All 16 adapters scored 0/30 on separate factual development items. | Repeated exposure improved recall of specific questions. Transfer remains unproven. Each total combines two complementary adapters. |

### What counted as a real improvement on 31 December?

The [mixed-batch follow-up](../reports/binding-cpu-2026-12-31/REPORT.md)
shows why the error breakdown matters. On two seeds, adding a loss for
competing answers reduced substitutions of another taught answer from
104 to 9 and from 103 to 19. Yet the correct counts also fell from 19
to 14 and 18 to 12 of 192. Counting just one kind of error would have
reversed the decision.

The [answer memory](../reports/memory-2026-12-31/REPORT.md) gave a
second warning. A word-count classifier and a combined neural and word
classifier both returned all 192 answers after two wording changes.
Both repeated every original answer when the question asked for a
different relation. The edited questions have no verified answers.
They show that rephrasing a familiar subject can be too weak a control
for an explicit memory.

On 723 reused choices, [adding a lexical scorer](../reports/lexical-2026-12-31/REPORT.md)
gained nine overall but lost seven on the 277 larger choice sets.
The [specialist follow-up](../reports/specialists-2026-12-31/REPORT.md)
failed during preparation. Only nine sources remained eligible under a
ten-source minimum. There is no independent confirmation of the
apparent small-set gain. The [reservoir audit](../reports/lexical-2026-12-31/RESERVOIR.md)
also found 57 extra records in earlier source pools. The impact on
previously fitted models is unknown.

### Did rephrasing test the right skill?

The [frozen readout comparison](../reports/readout-2026-12-31/REPORT.md)
let a small trainable network change the output distribution at every
generation step. Both methods used the whole vocabulary. With both
wording changes, a local readout scored 48 and 36 of 192 across two
seeds. Adding a persistent average of the prompt embeddings scored 40
and 37. Neither method solved any of the 30 separate factual questions.

The next [paired task](../reports/author-pairs-2026-12-31/REPORT.md)
used 192 other training questions about authors. Swapping two questions
while keeping the request for the first item fixed leaves the same
word counts but changes the answer. Full credit required both requests
in both orders. With changed wording and a new partner, learning which
question to use raised the number of fully correct pairs from zero to
seven of 96 on one seed. On the other seed the model always favored
the first question and scored zero. The test isolates one routing
failure while holding the words constant. All omitted conditions scored
zero, so even successful routing would only demonstrate a way to use
previously taught information.

In the [six-seed follow-up](../reports/scale-2026-12-31/REPORT.md),
scaling the logits before softmax improved stable marker routing from
one to six seeds. The exact paired sign probability was 0.0625.
Gains in fully solved pairs were smaller and inconsistent, with a
median of +1.5 out of 96. This separates deciding which field to
read from generating its answer. Reusing the prompt cache saved
50.92 seconds across 12 checked batches with 24 different readouts.
Every checked continuation matched the independent decoder.

### What happened after routing improved?

The [factorial study](../reports/weighting-2026-12-31/REPORT.md)
changed the representation of the selected question. First, it gave
more weight to tokens that distinguished one training question from
others in the same half. Second, it doubled the question signal
relative to the full causal state. The first change alone tended to
give the most individual hits. Combining the changes improved the
number of fully solved pairs on all six seeds.

The [next comparison](../reports/neighbors-2026-12-31/REPORT.md)
was registered before the first result was scored. It used another
192 original training questions. The two questions in each evaluation
pair shared at least 40% of their selected words by Jaccard similarity.
Each was taught with two less similar partners. The base and combined
methods both used the scaled selector.

| Cohort and primary condition | Base pairs / 96 | Combined pairs / 96 | Median paired gain | Wrong-partner answers, base → combined |
|---|---:|---:|---:|---:|
| Authors, changed wording and partner | 2–6 | 16–21 | +15 | 83 → 12 |
| Other facts, similar partner and neutral wrapper | 4–10 | 14–19 | +11 | 545 → 293 |

The ranges show six seeds per cohort. Wrong-partner counts sum
repeated primary observations, 384 per seed. The two-sided sign
probability was 0.03125 on each cohort. Each study used its own
seeds but repeated the same questions within the study. Neither the
individual responses nor the different seeds are independent samples
of new facts. The wrapper preserved the original question verbatim.

The second study also found a substantial cost. On practiced
pairings the combined method gave 249–268 correct answers of 384,
below the base at 307–319. Across all forms and repetitions its
16-token cutoffs increased from 148 to 837 of 13,824. Both methods
scored zero on omitted facts. This is evidence for a specific
improvement in composing taught answers under distraction. It
provides no basis for promoting a new general assistant.

A [post-hoc bound](../reports/cutoffs-2026-12-31/REPORT.md) separates
length from accuracy. Giving the combined method credit for every
truncated answer still leaves it 26–58 answers behind on the original
pairings of the second cohort and 2–16 behind on the first. Giving
the base the same advantage instead cannot erase the gain in fully
solved pairs on the changed prompts of either cohort. A future study
needs separate safeguards for practiced accuracy and length.

The [position follow-up](../reports/position-2026-12-31/REPORT.md)
tested whether marking each generated token's position could reduce
length stops. Battery discharge on AC forced a rest. The deadline
arrived with 27,648 of 36,864 sequences saved. Both cohorts remain
ungraded. The [next decoder measurement](../reports/packing-2026-12-31/REPORT.md)
could no longer fit and closed before launch.

### Did the choice interventions transfer?

A [contextual correction](../reports/context-choice-2026-12-31/REPORT.md)
trained on 23,943 examples gained one correct answer among the 446
small choice sets and lost seven on the 277 larger ones. The full
shared control reproduced all 723 earlier choices. The two
corrections trained in under three seconds combined, after over
33 minutes encoding the inputs. The stored scores make it possible
to evaluate new readouts without repeating that work.

A [token-level comparison](../reports/interaction-2026-12-31/REPORT.md)
used those cached scores. In 91.77 seconds it fitted four heads
and checked all decisions, with no change in any correction when
reversing the options. Attention scored 362, uniform pooling 360
and the shared model 363 of 723. The new head dropped middle tokens
on 180 longer question stems. No further test of these heads on
a fresh group was warranted.

On [a second external sample](../reports/support-2026-12-31/REPORT.md),
adding evidence from training text gave 259 correct versus 254
for shared, with 34 wins and 29 losses. The paired 95% interval
ran from −1.08 to +2.28 percentage points. The comparison with a
control using only option priors was also inconclusive. The 923
questions came from 12 other MMLU subjects. This comparison concerns
one retrieval policy. It provides no evidence about a change in
Qwen performance or the effect of adding layers.

The [sample size calculation](../reports/panel-planning-2026-12-31/REPORT.md)
illustrates why small changes are hard to confirm. Under independent
sampling and a hypothetical two-point gain, 923 groups would give a
paired test about 59% power if just one method were right on 7% of
groups. At 15% differing correctness, power would fall to 32%.
These scenarios are for planning a new comparison.

### Why the controls changed

The [choice review](../reports/choice-audit-2026-12-30/PAIRS.md) shows
how task mix affects apparent confidence. When comparing a correct
answer with an incorrect one, the shared model's score margin ordered
them correctly 66.49% of the time overall and 58.50% within the same
source and choice count. The latter figure fell to 52.65% on four or
more choices. Each source used a single choice count, so their effects
cannot be separated. These comparisons reuse development questions.

The [overnight attempt at factual acquisition](../reports/binding-2026-12-30/REPORT.md)
was prepared but could not start within the battery and time limits.
The later CPU run above has a separate registration and time budget.

On reused development tasks, [filtering and interleaving](../EXPERIMENTS.md#filter-only)
looked worse than ordinary sampling. Reconstructing the queues showed that
only 2.8% and 2.1% of choice prompts overlapped across the supposedly
comparable draws. The next study fixed every batch and checked the token
and label bytes within each window. That makes the ordering comparison
interpretable while still allowing recency and learning-rate effects.

The [efficiency results](../EXPERIMENTS.md#offline-queue) need their
own measures. Releasing finished cache rows and grouping requests raised
broad offline throughput from 31.37 to 39.10 items/s with unchanged
outputs. [Caching frozen training activations](../EXPERIMENTS.md#training-cache)
accelerated repeated training by 1.20–1.23×. All 2,112 paired probe outputs
agreed despite slightly different adapter weights. Neither comparison
establishes better answers.

### Limits for a paper

- Report comparisons within the same questions, grader and intervention.
  The September development total of 315 became 307 when the December
  grader rejected eight saved answers. The later 1,021-item set excludes
  43 scored pilot questions. A single accuracy curve across these sets
  would conflate changes in scoring, sampling and model behavior.
- Keep the 464, 816, 216 and 997 internal panels separate. They draw
  on familiar source distributions and are retired. Group exclusions
  cannot establish semantic independence. The two external draws each covered
  12 MMLU subjects with different filters and methods. Never pool repeated seeds as independent tasks.
- Cite linked primary reports and their exact denominators. Intervals
  usually quantify item sampling conditional on the trained models.
  Model selection, multiple comparisons and training variation remain.
  Include stopped runs, null results and post-hoc diagnostics.
- The register is a retrospective reading aid through 30 December.
  Dates come from run records, reports or dated changes. The
  [chat pipeline measurement](https://github.com/TimoKruth/SLM/commit/b61657537fc2528dc8fab09bcfcef71672efd959)
  is supported by a commit message. No new model runs were made for
  this reconstruction. Unrecorded work and private-only experiments
  may be missing.

## Before the 47-source restart

The earlier benchmark lists were retired on 16 September. Their results
remain **deprecated and ZIP-only**. The [archive guide](../archives/README.md)
and [hash index](../archives/legacy-index.json) explain the private backups.
The [public ZIP](../archives/deprecated-reports-2026-09-16.zip) contains
18 historical report members. Use their original context and dates
for historical work. Exclude these outcomes from current baseline selection.

| Period | Where to look inside the public ZIP |
| --- | --- |
| 7–8 September | The 11 September index covers code evaluation, broad mixtures, monitoring overhead, model sizes and random search. |
| 9–11 September | The same index covers size continuation, two research rounds, the parallel probe, parameter recovery and the long-horizon comparison. |
| 12–15 September | The 15 September index and adjacent report directories cover the second long-horizon block, expanded diagnostics, matched 75M confirmation, conservative FP32 and the JEPA assessment. |

From the repository root, list the records and read a historical index
directly in memory. Change the final member name to inspect an individual report.

```sh
zip=archives/deprecated-reports-2026-09-16.zip
unzip -Z1 "$zip" | grep '/REPORT.md$'
unzip -p "$zip" deprecated/results/2026-09-11/INDEX.md
```
