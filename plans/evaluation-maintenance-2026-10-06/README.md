# Evaluation maintenance preparation — 6 October 2026

[`preparation.json`](preparation.json) records fresh CPU-only development plans
for the SLM, both non-reasoning Qwen references, and both reasoning references.
Each admits all **1,269 development tasks**. The profiles, checkpoint, datasets
and generation budgets are unchanged. No campaign inference or training started.

Each new plan records its selected task counts per source and pins the updated
runner. All snapshots passed the new read-only input inspection. Earlier
September snapshots remain preserved; their pinned code is stale and they must
not be used to start a new run.

```sh
.venv/bin/python -m benchmark_eval.inspect \
  --run runs/eval-settings-2026-10-06-slm97m-dev
```

The inspection hashes pinned inputs, including the SLM checkpoint, without
initializing a model. Ollama blob hashing was not repeated during this
preparation; the evidence explicitly counts those unchecked blobs. Full blob
verification remains mandatory at any explicitly authorized start, alongside
fresh mains/PowerWatch, memory and GPU-lease admission. These snapshots provide
no new whole-run budget or start authorization.

The maintenance fixes cancellation during child creation, stale per-task timers,
task wall-clock limits, and failure cleanup/reporting. Saved responses are
synchronized before completed-task counts advance. Reports retain unreached
sources and partial denominators. Shared backend startup/cleanup now lives in
one base class. Task validation also preserves modality restrictions on imported
legacy records and rejects malformed suites before execution.

Validation: **249 tests passed on CPU**, including the two opt-in private corpus
checks (`.venv/bin/python -m pytest -q --with-local-data`). This includes **37 new
regression cases** over the 212-test baseline. All **337 SLM + 51 Qwen historical
frozen input hashes** match. Mock tests and input checks do not establish real
model performance, compatibility or official benchmark comparability.

See [development guidance](../../DEVELOPMENT.md) and
[evaluation settings](../../BENCHMARK_SETTINGS.md).
