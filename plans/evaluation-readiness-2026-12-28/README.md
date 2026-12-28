# Development preparation on 28 December 2026

[Aggregate inspection evidence](preparation.json) covers five new version 2
plans at runner commit `4fb2354`. All 1,269 development tasks from 46 sources
passed input allocation in each profile. The SLM retained its 1,024-token
context and had 247–1,006 tokens available per answer. The Qwen profiles used
their existing standard and reasoning budgets. Optional long-context profiles
were outside this check.

All five directories were unused and passed read-only inspection against
their recorded digests. A separate streaming SHA256 pass verified all ten
unique Ollama blobs against the local manifests. No model was initialized.
There was no new campaign inference, training, retry, budget or adoption.

The historical SLM plan still matches all 337 inputs. The published checkpoint
digest, tokenizer and architecture match. The stopped Qwen comparison matches
50 of 51 historical inputs. Its pinned executable digest starts with
`75b6b83a`. Installed Ollama 0.40.21 has digest prefix `758fbe35`. The strict
workstation check reports this mismatch. The historical plans remain unchanged.

The new plans pin the currently installed binary and use the previously
captured model metadata. Actual compatibility, available memory, AC power,
PowerWatch freshness and GPU ownership require a separately authorized start.
An Ollama metadata mismatch will stop execution before a benchmark prompt.
The October snapshots have been superseded.

```sh
.venv/bin/python -m benchmark_eval.inspect \
  --run runs/eval-readiness-2026-12-28-slm97m-dev \
  --plan-sha256 68116dfce2f25bb42a96d981259b2f6649c0886b8422c1fe9e6e265d8dec7b16
```

See [operations](../../OPERATIONS.md) for admission, cancellation and auditing.
