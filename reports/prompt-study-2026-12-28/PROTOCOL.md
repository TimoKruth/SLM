# Controlled development prompt study

The [completed comparison](REPORT.md) records the results and audit of the
one authorized pass.

The [design](design.json) binds a single SLM generation plan to the question
set, renderer and grading code. It covers the 43 internally scored tasks from
the December pilot, drawn from 38 sources in 11 families. Nine tasks needing
other graders are excluded. HotpotQA has no safe direct holdout. The sample
has already informed the policy and cannot serve as independent validation.

## Before generation

Use the final chronological 97.54M checkpoint, native 1,024-token context,
greedy decoding, 256 output tokens and a fresh cache per request. Interleave
three prompts per item and rotate which goes first. Hold the underlying
question, task order, model, answer policy, per-item deadline (60 seconds)
and output allowance constant. All 129 prompts fit the full allowance.

- **Original** uses the training-style question with no suffix.
- **Pilot** repeats the previous explanation and marked final-line request.
- **Revised** appends one brief, source-specific direction. For math it
  removes the conflicting request for an explanation. For displayed options
  it asks for the option text, including QASC and AQuA.

One monitored SLM run has a shared 600-second limit, one pass per prompt,
no restart or extension. No Qwen generation, training, confirmation use or
automatic adoption. A STOP or incomplete run blocks paired reporting.

## Grading

The primary result is correct answers out of 43 under one shared policy.
A single line or one unambiguous terminal final-answer line is extractable.
Record marked and bare answers separately. A bare answer can still contain
unwanted prose. Record a valid option independently of whether it is correct.

For 17 lettered tasks, validate consecutive labels, unique normalized text
and any stored option list before use. Accept exact option text, a letter,
or a letter with matching text. Reject conflicts and partial matches. Compare
GSM8K numbers as finite decimals. Keep canonical TriviaQA keys and the existing
source-specific proxies for other answers. No fuzzy matching or credit from
searching explanations. Count cutoffs in the denominator. The original scorer
on raw text is secondary and has different formatting expectations.

Also report pairwise changes, generated tokens and stop counts. Flag overlaps
of three consecutive words unique to the added instructions and six-word
sequences seen at least five times within one answer. These are exploratory
indicators. The earlier post-hoc diagnosis used five words for overlap.
The original prompt has no added instructions by construction.

## Reproduction

The [study module](../../prompt_study/study.py) passes rendered prompts as
externally graded tasks to the frozen runner. The runner records ungraded
generation by design. The local study grader independently verifies completed
generation, task order, budgets, policy hashes and the pinned development
suite before comparing the answers. It does not send responses to a service.

On the workstation, use a fresh parent directory for preparation. Never
reuse a started directory. A new run requires its own authorization.

```sh
.venv/bin/python -m prompt_study.study prepare --run runs/NEW-STUDY/evaluation
.venv/bin/python -m prompt_study.study check --run "$RUN" --plan-sha256 "$DIGEST"
# Use the monitored launcher in OPERATIONS.md only after approval and admission.
.venv/bin/python -m prompt_study.study report --run "$RUN" --plan-sha256 "$DIGEST"
.venv/bin/python -m prompt_study.study replay
```

The [saved pilot replay](replay.json) verifies the published hashes of
the original plans, 52-task suite and response journals, plus all 156 grades.
It is an offline sensitivity check. The installed Ollama executable changed
after the December pilot, so current full Qwen runtime audits flag drift.
Replaying the revised policy on the same saved answers gives 6 SLM, 31 Qwen
3.8 and 30 Qwen 4 correct out of 43. The original 6, 23 and 25 remain the
published results. This check illustrates how much the Qwen ordering depends
on accepted answer forms. It cannot establish a model ranking.
