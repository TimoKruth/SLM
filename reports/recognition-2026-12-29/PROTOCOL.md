# Numeric candidate recognition

Use the [paired arithmetic questions](../arithmetic-2026-12-29/PROTOCOL.md)
and the same four frozen checkpoints. Score four candidate completions per
question by summing causal log probabilities of the number and EOS under
the original question. Include the true answer, one operand and two
alternatives near the answer. Prefer equal token count and decimal width.
Reuse the candidates across formats. The network never sees the option list.
Candidates depend on the key, so these results cannot be interpreted as
free generation or compared with the broad Qwen pilot.

Primary endpoint is both answers correct per displayed pair, out of 256.
Compare with the same candidates scored without the arithmetic question.
Also subtract that control log probability from each conditional score to
diagnose preference for common numbers. Count ties as misses. Report operand
choices and split by format and operation. Independent uniform guessing would
average 128 correct items and 16 complete pairs. These expectations are
illustrative. The no-question control measures bias on the actual choices.

The development budget is 480 seconds including verification, four sequential
SLM phases, one fixed-work performance probe and cleanup. No training or
adoption. Use the existing launcher configuration with light monitoring,
shared GPU lease, parent liveness, mains, PowerWatch and two clocks. For
these SLM-only phases allow the stock loopback Ollama app to serve other
clients only with no resident models or runners. Recheck throughout and stop
on contention. Do not send evaluation data to that app.

On the base model score the same 64 candidates in batches of 1, 8 and 32.
Warm each size, rotate order for three rounds and synchronize scores on each
batch. Check agreement within absolute 0.003 and relative 0.0001 log units.
Use batch 32 for the full diagnostic. Report median fixed-work times.
