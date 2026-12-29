# Development

Use Apple Silicon macOS, uv, Make and Node.js 20 or newer. From a clean
checkout, run the same checks as CI.

```sh
make setup
make check
```

The Python 3.12 environment comes from the original frozen lockfile. The
read-only doctor walks the active dependency markers, checks installed
versions, verifies both plan digests and remaps the 47 frozen project inputs
to the checkout. Ruff runs via a pinned uvx environment. Its scope in
`ruff.toml` excludes frozen code. Run `make lint` or `make test` individually
to isolate failures. No Make target starts a real campaign.

Pytest selects the MLX CPU device before collecting tests. Numerical tests create
tiny synthetic models in temporary directories. Backend lifecycle tests use
mocks and short-lived Python subprocesses. They do not start a training campaign,
load the saved 97M checkpoint, or start Ollama.

Three checks require private local files, including the paired training batches
from the December screen. They are skipped by default. Include them on the
original workstation with the following command.

```sh
.venv/bin/python -m pytest -q --with-local-data
```

For a full workstation check, `make check-local` also verifies the final
checkpoint and both original campaigns, including the separate Qwen worktree
and installed Ollama executable. An external software update can fail that
historical check even when every test passes. See [operations](OPERATIONS.md).

For a focused evaluation-runner change:

```sh
.venv/bin/python -m pytest -q tests/benchmark_eval
```

## Where changes belong

- `benchmark_eval/`: current configurable evaluation preparation, task contracts,
  backends, monitored runner, aggregate reporting and read-only inspection and audit.
- `slm/artifacts.py` and `slm/chat.py` validate local checkpoints and provide terminal chat.
- `training_dashboard/`: read-only display of campaign progress.
- `tests/`: synthetic regression tests; raw benchmark records remain local.
- `prompt_study/`, `screening/` and `wording/` implement the December protocols.
  The studies pin these directories, including their Python file inventories.
  Keep them unchanged for audits. The [screen audit](tools/screen_report.py)
  is itself a frozen input to the [wording study](reports/wording-2026-12-29/PROTOCOL.md).
  Its [replay command](OPERATIONS.md#instruction-wording-study) requires the
  original workstation artifacts.

Read `AGENTS.md` before changing training, scoring, monitoring or data preparation.
Historical plans pin hundreds of files by SHA256. Preserve those exact bytes;
new behavior should use a separate module when a dependency is frozen. In
particular, do not rewrite `pyproject.toml`, `run_slm.py`, numerical code or old
scorers merely to modernize their formatting.

## Prepared evaluation snapshots

Version 2 plans are required for new evaluations. Preparation is CPU-only and does not authorize inference. Use a new output
directory each time; changing a pinned dependency makes an existing snapshot
stale. Inspect it with:

```sh
.venv/bin/python -m benchmark_eval.inspect \
  --run runs/new-slm-evaluation --plan-sha256 EXPECTED_PLAN_HASH
```

The JSON output lists all mismatches or unreadable inputs. Exit code 0 means the
checked inputs match and the run has no prior-start/STOP markers; 1 means a stale
or used snapshot; 2 means the plan cannot be read or parsed. This does not check
live power, resources, GPU ownership or model compatibility. Ollama blob hashing
is optional here (`--verify-model-blobs`) and mandatory at actual start; the output
explicitly counts unchecked blobs. SLM checkpoint bytes are ordinary pinned
inputs and are always hashed.

Only an explicitly approved start and whole-run budget permit evaluation through
`benchmark_eval.launch`. Cancellation, power loss and deadlines stop owned
processes, retain completed responses, and prohibit automatic retries or budget
resets. In-flight cancelled answers are not graded. Generation's per-task timer
ends when its response is accepted; grading, persistence and cleanup still count
against the fixed whole-run deadline.

Do not commit datasets, model weights, generated responses, local process logs or
private benchmark content. Publish only curated aggregate evidence. Mocked tests
and successful plan checks establish software behavior, not model quality or
official benchmark comparability.

Use [the audit procedure](OPERATIONS.md#verify-completed-or-partial-evidence)
to verify terminal results with the original plan digest. Tests use miniature
checkpoints and a synthetic backend through the actual light monitoring hook.
