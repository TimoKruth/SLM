# Causal decoders at 100 million training tokens

1 January 2027. The question is whether the 26-layer model chooses more
correct answers than the 12-layer model at comparable exposure. Use each
model's first full update above 100 million targets. The control is the
original September causal model's token snapshot at 100,000,715. The
candidate must match the [continuation](../hundred-2027-01-01/PROTOCOL.md)
prediction of 100,001,612. No later checkpoint or fitted head. Code base
eef07c5 plus the accompanying comparison modules.

## Independent questions

After verifying both endpoints, freeze the inputs, scoring procedure and
policy before a single private draw. Read only subject, question and choices
from the local MMLU test table for selection. Use the 18 subjects listed
in the panel module, disjoint from both previous studies. Limit to 150
per subject without replacement. Require at least 900 items from at least
15 subjects. A subject may fall below quota. Stop without redraw on failure.
Keep the random seed, row indices and prompts private and freeze their hashes.
Retire the entire selected panel from subsequent experimentation.

Require four parseable distinct answers, no relative option references
identified by the project's quality filter, at least 12 words in the stem,
no control tokens and space for each complete answer and 128 generated
tokens. Apply practiced variants across the candidate frame and block prior
internal prompts, known passages and previous external question overlaps.
Reject any stem sharing a consecutive 12-word sequence with Fresh47 prompts
or answers from any partition or with another selected stem. These checks
cannot exclude paraphrases or guarantee semantic independence.

## Same prompts and grading for both models

Run 98M then 197M. Use the same FP32 causal interface, tokenizer, prompts,
option order and contexts. No tools, retrieval, demonstrations, fine-tuning
or prompt optimization. Two readouts on the same questions give one paired
sample. Seal both prediction journals before opening the answer key. Withhold
all external results if either journal is incomplete.

- Primary accuracy uses the highest mean conditional log probability per
  token of each displayed answer text including its end token. Score with
  all options visible. Break exact ties in display order.
- Secondary accuracy uses greedy generation in batches of four. Accept
  exact option text or an unambiguous single option letter after case and
  whitespace normalization. Count ambiguous answers, invalid formats and
  128-token cutoffs as wrong. Report cutoffs and invalid responses.
- Repeat the fixed 31-source development answer-loss check for both models
  on identical filtered batches. Use this reused diagnostic separately from
  external accuracy. Neither its examples nor its scores select a checkpoint.

Report paired wins and losses and a 95% percentile interval for the pooled
accuracy difference from 10,000 paired within-subject bootstrap draws
(seed 30122033). Require a strictly positive lower endpoint plus a positive
equal-subject mean difference for evidence favoring the larger model.
Report actual counts and differences even on a miss. The interval describes
question sampling conditional on these subjects and weights. One training
seed, differences in filtering and potential within-subject dependencies
limit inference. This is a private subset with a local prompt and grader.
No official MMLU score, equivalence test or automatic model change.

One 3,600-second window from supervised start covers verification, inference,
grading and shutdown. Offline CPU preparation precedes admission. Use
PowerWatch, shared GPU lease, memory and mains checks, light monitoring,
charge pacing and rest as in training. Failure, STOP, mains loss, bad
telemetry, 45% charge, serious thermal pressure or either deadline ends
the run. No retry, extension or Qwen evaluation.
