# Chat with the trained SLM locally

## Start through the project skill

Ask **"Start the latest trained SLM for chat"** or invoke **`$start-latest-slm`**.
The project skill lives in
[.agents/skills/start-latest-slm/SKILL.md](.agents/skills/start-latest-slm/SKILL.md).
It checks current campaign records, resolves the latest complete checkpoint,
and opens chat in a Terminal window you can type into. It starts inference only;
it does not resume training. A question supplied with the request can instead
be answered directly using the one-shot interface.

The skill selects the latest completed, non-deprecated training campaign from
local evidence. The plain command below uses the configured default campaign
and its `latest.json` pointer; it does not search across campaigns. Use `--model`
to choose a different campaign manually.

## Start from a terminal

Run from this repository on the Apple Silicon Mac with the existing Python 3.12
environment. Use `make setup` to install dependencies. Check the latest
checkpoint, architecture, tensor byte ranges and tokenizer before starting chat.

```sh
.venv/bin/python -m tools.doctor --model runs/fresh47-97m-2026-09-16
```

For the baseline directory this also verifies the published weights digest
and train-only tokenizer digest. Chat itself checks structure and uses strict
weight loading. Start an interactive session with the following command.

```sh
.venv/bin/python -m slm.chat
```

This loads the latest complete checkpoint from
`runs/fresh47-97m-2026-09-16/model` once. Currently that is the final chronological
`checkpoint-0215720` (97.54M parameters). The startup message prints the exact
weights path. It runs on CPU by default. For faster Apple GPU inference:

```sh
.venv/bin/python -m slm.chat --device gpu
```

GPU mode holds the project's exclusive GPU lease and refuses to run if another
cooperating workload owns it. Exit with `/quit` or Ctrl-D to release memory and
the lease. Ctrl-C cancels the current answer and returns to the prompt.

Commands:

- `/reset`: clear conversation history.
- `/multiline`: paste a question, passage, or code; finish with `/end` on a new line.
- `/help`: show commands.
- `/quit` or `/exit`: close chat.

Answers use greedy decoding, with a default limit of 128 output tokens and a
60-second budget checked between decoding steps. Set `--max-tokens 256` or
`--max-seconds 120` as needed. Answers appear when generation finishes. The
interactive interface reports when an answer reaches a token or time limit.
After every answer it also shows output tokens, elapsed seconds and tokens/s
on stderr. The rate includes model prompt processing and generation through
text decoding; it excludes model loading, prompt tokenization and user typing.
CPU/GPU choice, prompt length and answer length affect this live measurement.

For a single answer or use from another local program:

```sh
.venv/bin/python -m slm.chat --prompt 'What is a rainbow?'
.venv/bin/python -m slm.chat --prompt 'What is a rainbow?' --json
printf 'Explain this sentence:\nThe cat is sleeping.\n' | .venv/bin/python -m slm.chat --prompt - --json
```

JSON includes `text`, token counts, `stop_reason`, elapsed `seconds`, `tokens_per_second`,
`dropped_turns`, and the checkpoint path. Diagnostics go to stderr; stdout is
the answer or JSON. Invalid inputs and missing artifacts return a nonzero exit.
Plain one-shot answers also print the speed on stderr. A zero-duration
measurement has a null rate; an empty answer with positive duration has 0 tokens/s.

To select another trained checkpoint of this project's architecture, supply its
model directory (containing `config.json`, `tokenizer.json`, and checkpoint
directories), or its parent campaign directory:

```sh
.venv/bin/python -m slm.chat \
  --model runs/fresh47-97m-2026-09-16/model \
  --checkpoint checkpoint-0215720
```

There is no fallback to `best.safetensors`. This is inference only: it does not
train, resume a campaign, run benchmark suites, modify weights, write chat logs,
or contact a service. Conversation state lives in memory until reset or exit.
PowerWatch continues independently; this interactive tool is separate from the
monitored training/evaluation launcher.

The model was trained on benchmark question/answer records, not assistant
conversations. Free-form chat and conversational memory may be poor. Each new
question uses its original `<bos><question>…<answer>` format; earlier turns are
included as complete question/answer records. Oldest turns are removed as needed
to reserve answer space within the 1,024-token context. The current question is
never silently truncated. Use `--no-history` for independent questions in the
same session, which is closer to its training and evaluation use. Literal model
control tokens in user messages are rejected.

## Ollama

This interface runs the model directly with MLX; it does not register a model in
Ollama. [Ollama's import workflow](https://docs.ollama.com/import) accepts model
artifacts via a Modelfile. This project's safetensors file uses custom tensor
names, fused QKV weights, a tied output embedding, and a project-specific config
and tokenizer. It is not a ready-to-import Hugging Face/Ollama model directory.
A reliable Ollama export would need architecture/tensor/tokenizer conversion
and numerical parity checks. No such conversion is claimed here; direct loading
retains the existing checkpoint and inference implementation.

## Answer a small batch

The optional batch command uses the verified September checkpoint. It
ranks supplied choices by mean conditional log probability including EOS
and generates other answers in a shared batch. Input is a JSON array on
stdin with one to eight independent questions and at most 64 KiB total.
Supply two to eight distinct single-line choices without labels. The
command adds labels to the question. No answer key is accepted.

```sh
printf '%s\n' '[{"prompt":"Which is a color?","choices":["red","desk"]},{"prompt":"The sky is"}]' | \
  .venv/bin/python -m fastcycle.answer --max-tokens 64 --seconds 60
```

Output is one JSON array in input order. Each answer identifies its method.
`limited` means the free response used all reserved output tokens. A
selected option can still be wrong. The default CPU path runs locally.
Add `--device gpu` for the GPU lease and live resource checks. The time
limit includes loading and is checked between operations. The tool does
not interrupt an individual device operation. It stores no conversation.
Use the monitored launchers for benchmark work. See the [development
results](reports/batched-2026-12-29/REPORT.md) for limitations.

## Assisted answers

Use `--assist` to run the [20/43 development configuration](reports/adapter-2026-12-29/REPORT.md)
on the original workstation. It requires the September weights, matching
tokenizer and the private TriviaQA and TyDiQA training partitions. The
index is rebuilt in memory once per command. Use a single input array for
several independent questions. The original chat and unassisted batch
commands retain their previous behavior.

```sh
printf '%s\n' '[{"prompt":"Data\nTable:\nScore | Frequency\n1 | 2\n3 | 4\n6 | 3\n\nQuestion: How many scored at least 3?"}]' | \
  .venv/bin/python -m fastcycle.answer --assist --seconds 60
```

This example should return `7`. The output contains `native` for the
adapter's model answer, `answer` for the assisted response and `assistance`
for the method applied, or null. Per-question seconds exclude loading and
index construction. Assisted questions run sequentially with a 256-step
generation ceiling and the usual 1,024-token context check. Use
`--device gpu` for the guarded GPU path. For plain questions the command
adds a short-answer contract. It preserves a supplied pilot contract.
The exact wording and layout matter. Check calculations and retrieval
against the original source before relying on them.

## Experimental shared model

Run this from the checkout on the training Mac. It reads a JSON array
from standard input and writes a JSON array in request order. The model
returns a span from a supplied passage, the selected choice text, or
a generated answer. Check the returned `method`, `tokens` and `limited`
fields. The `status` field reports `answered`, `empty` or `limited`.
An empty answer means generation stopped without usable text. A limited
answer may be incomplete. Both are returned as generated. Even an
`answered` result can be wrong. Free text can also match a supported template.

```sh
.venv/bin/python -m fastcycle.try_joint --precision int8 --seconds 60 <<'JSON'
[
  {"passage":"A blue boat arrived at noon.","question":"When did the boat arrive?"},
  {"prompt":"Which is a colour?","choices":["blue","boat"]},
  {"prompt":"What is two plus three?"}
]
JSON
```

The default here is FP32 on CPU. The normal chat command still uses the
September model. Choose `fp32`, `fp16`, `int8` or `int4` explicitly to
compare representations. Only the FP32 model participated in the locked
comparison. Use `--device gpu` only with a free GPU lease, mains power
and fresh PowerWatch telemetry. This is a local tool. It starts no server.

Use one to eight requests and at most 64 KiB of JSON. Give two to eight
distinct single-line choices. Keep passage questions on one line. The
model has a 1,024-token context and reserves 256 tokens for free answers.
It can be confidently wrong, particularly on calculations and factual
questions. See the [measurements](reports/overnight-2026-12-30/REPORT.md).

### Move a private copy between local checkouts

A clean checkout supplies code and checksums. Weights and the tokenizer
remain private. Export once on the training Mac to a **new** directory
directly under `runs`. The output contains only the tokenizer, weights and
manifest. Keep the directory private and outside version control.

```sh
.venv/bin/python -m fastcycle.joint_artifact --precision int8 --output runs/my-int8-copy
.venv/bin/python -m fastcycle.joint_artifact --verify runs/my-int8-copy
printf '%s\n' '[{"prompt":"Which is a colour?","choices":["blue","boat"]}]' |
  .venv/bin/python -m fastcycle.try_joint --bundle runs/my-int8-copy --seconds 60
```

Use the absolute bundle path when calling from a different checkout.
The loader checks the manifest, exact weight bytes and tokenizer hash
against the audited evidence. The read-only `--verify` command performs
the same checks and reports the total bytes in the required files without
starting inference. A `STOP` file in the bundle directory
prevents inference. Time limits apply after input is read.

### Optional offline batching and short answers

Add `--packed` to process up to 128 requests in one JSON array up to
1 MiB. Groups stay bounded to eight requests per model batch. The output
order follows the input. This is most useful for queued work. The
[throughput measurement](reports/overnight-2026-12-30/PACKED.md) used the
plain FP32 model on GPU. Other devices and weight formats can round
differently.

Add `--adapters short` with FP32 or 8-bit weights for concise open answers.
The option scorer and passage reader retain their own paths. This can
suppress useful explanation and still produce a wrong answer. Omit the
flag for ordinary generation. Include the same flag at export to package
the extra 2.85 MB privately. A bundle declares its own adapter profile
and rejects conflicting flags or an altered adapter. The September chat
command is unchanged.

### Faster CPU inference from a small file

On CPU, add `--expand-cpu` when memory permits. It unpacks the verified
8-bit or 4-bit weights once into FP32 memory, retaining the quantization
error. The file stays compact. No model or cache is written to disk.

```sh
printf '%s\n' '[{"passage":"A blue boat arrived at noon.","question":"When did the boat arrive?"}]' |
  .venv/bin/python -m fastcycle.try_joint --bundle runs/my-int8-copy --expand-cpu --seconds 60
```

On this Mac the expanded 8-bit path peaked around 726 MiB in a small
CPU smoke test, versus 288 MiB using compressed arithmetic. Memory and
latency depend on the batch. Keep the ordinary path when memory is tight.
[Measured costs and limitations](reports/overnight-2026-12-30/CPU.md)

### Choice review

Add `--choice-details` to `python -m fastcycle.try_joint` for option
questions. The existing two scoring passes also return a `choice_details`
object. Its `selected` and `runner_up` are zero-based indices in the
original order. `margin` is the winning mean logit minus the next-highest
mean logit. `order_agrees` says whether the forward and reversed lists
yielded the same winner. Ties follow the original index order.

This adds no extra model calls and leaves generated and passage answers
alone. A small gap or disagreement can flag a question for review.
Even a large gap can accompany a mistake. See the [development analysis](reports/choice-audit-2026-12-30/REPORT.md)
for how often each pattern occurred and how the number of choices affects it.

On questions with four or more options, comparing correct and incorrect
answers within a source gave only [52–54% concordance](reports/choice-audit-2026-12-30/PAIRS.md)
across three networks. A large margin is a weak reason to trust such
an answer. The margin is in model score units, never a probability.
