# Does training on competing evidence improve comprehension?

**Keep the September model.** Neither continuation showed a clear improvement
in generating exact answers. The contrastive model lost five correct answers
relative to matched supervised training and two relative to the parent. Both
continuations scored below the parent on the broader development check.

## Results

All three models answered two different questions about each of 224 passages.
Generation received the original question and passage alone. Matching was
a separate computation that supplied both answers and required using each
exactly once.

| Model | Generated correctly / 448 | Both generated correctly / 224 | Joint matches / 224 | Broader development / 1,021 |
| --- | ---: | ---: | ---: | ---: |
| September | 63 (14.1%) | 2 | 183 | 293 |
| Supervised | 66 (14.7%) | 5 | 186 | 283 |
| Contrastive | 61 (13.6%) | 5 | 183 | 286 |

The primary contrastive comparison gained 3 free answers and lost 8
against supervised training. The difference was −1.12 percentage points
with a 95% paired bootstrap interval from −2.68 to +0.22. Against the
parent it gained 19 and lost 21 (−0.45 points, interval −3.13 to +2.23).
Supervised training gained 21 and lost 18 against the parent (+0.67 points,
interval −2.01 to +3.35). All intervals include zero. The 10,000 resamples
preserved whole passages within sources. They measure variation across
these passages. One training seed cannot establish variation across runs.

### Free answers by source and length

| Development subset | Questions | September | Supervised | Contrastive |
| --- | ---: | ---: | ---: | ---: |
| DROP | 200 | 17 | 19 | 20 |
| TyDi QA | 200 | 39 | 44 | 38 |
| Quoref | 48 | 7 | 3 | 3 |
| Both questions and either completion fit 256 tokens | 152 | 24 | 29 | 27 |
| At least one combination exceeds 256 tokens | 296 | 39 | 37 | 34 |

Length rows repartition the same questions. The two continuations gained
some short answers and lost longer ones. Source and length vary together,
so these descriptive slices cannot isolate a length effect. Both new models
solved five complete pairs, all from TyDi QA. Each hit the 64-token cap
once. The parent had no cutoffs. The grader used one stored reference
with case and whitespace normalization. Some other valid phrasings may
therefore count as misses.

## Why matching looks much easier

The parent matched both supplied answers to the right questions on 183
passages. An [exploratory replay](diagnostic.json) removed the one-use
constraint while keeping the same likelihoods. When deciding each question
separately, it preferred the same answer twice on 134 passages. Of its 183
successful joint matches, 98 came from this situation. The joint comparison
can succeed by measuring which question favors one answer *more*, even if
the model prefers that answer for both questions.

| With both alternatives supplied | September | Supervised | Contrastive |
| --- | ---: | ---: | ---: |
| Individual decisions correct / 448 | 304 | 295 | 299 |
| Both decisions correct / 224 | 85 | 75 | 80 |
| Same choice for two questions / 224 | 134 | 145 | 139 |

The original model produced text found somewhere in the passage for
260/448 questions, yet only 63 answers matched the reference. Copying
alone is insufficient. A useful next experiment would teach the model to
locate the answer's start and end within the full passage, evaluate it
without supplied alternatives and check longer contexts separately.

## Scope and reproducibility

Two fresh optimizers continued the same September weights for 1,000 FP32
updates each. Both saw the same 1,000 paired passages and 4,000 balanced
replay draws across 47 training sources. The only objective difference
was the extra penalty for preferring swapped answers. All 5,923 unique
positive question-answer pairs were drawn from training. Rebuilding the
batches, paired requests and keys produced byte-identical inputs.

The 448 questions came from Fresh47 development groups outside the standard
suite. They were selected for distinct answer spans and shared passages.
This is development evidence. No independent panel was scored. The broader
comparison used the 1,021 scored nonpilot items, the saved September answers
and the same original grader. The December pilot, retired synthetic challenge
and September confirmation were excluded from evaluation.

Training completed in 488.2 seconds and evaluation in 418.1 seconds, within
the 1,200- and 900-second caps. All 61 PowerWatch samples showed AC power
and normal thermals. Median time to first generated token on the reading
questions was 25.8 ms for September, 38.7 ms for supervised and 26.6 ms
for contrastive. Timing reflects sequential runs on a shared workstation.
Both score audits agreed byte for byte. No checkpoint was promoted.

[Protocol](PROTOCOL.md) · [Aggregate results](aggregate.json) ·
[Local audit instructions](../../OPERATIONS.md#matched-evidence-training)
