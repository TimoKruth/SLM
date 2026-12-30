# Can a small factual adapter retrieve what it was taught?

This follow-up isolates acquisition and forgetting. It does not measure
general reasoning. All facts come from the already screened original
training records. Use the same 240 examples as Repeat. Restart from
the unmodified shared model for each fit. No new held-out facts enter
training. Never select a checkpoint from the diagnostic curves.

## Training

Attach a new rank-16 adapter to the top six blocks of the shared causal
backbone, keeping every original weight frozen. Use the project's existing
QKV, attention output and feed-forward down projections (712,704 trainable
parameters). Use AdamW with the existing betas and norm clipping, weight
decay 0.01, peak learning rate 0.0003, 60-step warmup and cosine decay to
10% at 960 updates. Match 7,680 presentations of 240 facts per fit with
eight examples per update, 32 presentations of every fact.

- Blocked trains six successive sets of 40 shuffled questions. Finish 32
  rounds of a set before advancing. Earlier answers may be forgotten.
- Spaced shuffles all 240 questions afresh in each of 32 rounds.
- Varied keeps exactly the Spaced schedule and alternates four instruction
  frames over rounds. The other arms use only the original instruction.

Use two seeds in opposite order. The same seed controls initialization
and the initial group permutation in each comparison. Test the final
reloaded adapter. Record the loss per update and six blocks of 160 updates.
No earlier model is eligible. Keep the adapters private and separate.

## Evaluation

Use greedy 16-token generation with exact case and whitespace normalized
answers. Length stops count as misses. Compare the parent and all six
adapters on all 240 facts in their original wording and with the held-out
instruction from the first study. The question itself stays the same.
Measure 96 training questions omitted from both stages as a separate
control. Assess both the 30 factual development questions and total
development accuracy by replacing only prompts with the original factual
header, keeping every other answer fixed. Use the normal 256-token limit
for the development questions. Check the original subset of 96 against
the learning experiment to verify consistent scoring.

Report the effect of spacing versus blocking and instruction variation
versus spacing separately by seed. Check recall by presentation group.
Treat recall on exposed questions as memorization, including when only
the instruction changes. Development questions remain familiar. No
external transfer claim or automatic use of any adapter. One supervised
attempt, capped at 1,200 seconds including evaluation, ending no later
than 21:00 CET. No retry or extension.
