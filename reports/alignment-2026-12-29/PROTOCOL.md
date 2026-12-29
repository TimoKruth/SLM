# Answer-only alignment screen

Start from September checkpoint 0215720. Reuse the [A training draws](../screen-2026-12-29/PROTOCOL.md)
and all 47 sources. Set loss to zero through the prompt and after EOS.
Predict all answer tokens and EOS. Project only selected hidden states to
the vocabulary, padding unused projection positions with zero loss. Use
FP32, a new AdamW optimizer, the original screen's clipping and warmup,
batch two, seed 20261229 and exactly 1,000 updates. No checkpoint selection.

Alternate eligible records per source. For each selected occurrence that
fits, append the December pilot request and use a single marked final line
that satisfies the original grader. Recover simple math targets from the
training answer. Retain the entire original example when validation or
space fails. Keep external tasks unchanged. Preserve all record boundaries
between sequences. Exclude overlapping groups and exact prompt-answer pairs.
Use no teacher answers or test records in training. Masking and formatting
change together, so no attribution to one component is possible.

Compare the final weights on the same 52 pilot prompts with the three
hash-verified December journals using the same scorer. Count all 43
internally graded items. Nine require external evaluation. Use greedy
decoding, the remaining context up to 1,024 tokens and a 240-second task
cap. A pilot improvement requires more than the default's six correct.
Reaching 25 matches the higher observed Qwen count on this small development
sample only. It cannot demonstrate statistical equivalence or general parity.

Check for regression on the full original development suite, including
the overlapping pilot questions, using the December screen grader and
256 output tokens, 60 seconds per item. Require at least the A control's
315 correct among 1,064 for retention. Record per-family and per-source
metrics, token throughput and median time to the first generated token
including tokenization with a loaded model. No confirmation, adoption,
retries or extensions. The combined cap is 2,400 seconds. Keep shared
lease, PowerWatch, AC, memory, process and deadline checks and light
monitoring throughout, as in the [recognition study](../recognition-2026-12-29/PROTOCOL.md).
