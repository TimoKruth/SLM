# Three matched training comparisons · 30 December 2026

Use the shared 97,539,072-parameter FP32 model throughout. Keep the two
previously audited Fresh47 schedules and the same 1,021 nonpilot
development questions. Use no confirmation or external questions.
The 768-question draw was screened against these same Fresh47 splits
before its retirement. No new examples are sampled.

| Experiment | Candidate | Control | Only change |
| --- | --- | --- | --- |
| Objective | CE | Margin | Remove the extra hinge term from the choice loss |
| Learning rate | Slow | CE | Multiply the whole learning rate schedule by 0.25 |
| Lower layers | Frozen | CE | Freeze the tied embedding and blocks 0 through 7 |

Margin uses the previously recorded 98M development responses for
each matching seed. Recheck hashes and the saved input schedules.
CE trains every layer with plain choice cross-entropy, peak rate 8e-6.
Slow peaks at 2e-6 for all objectives. Frozen keeps the CE schedule
and trains the upper four blocks, final normalization and both heads.
Check the frozen tensors byte for byte against the shared start.

Train CE, Slow, Frozen for seed 30124001 and reverse that order for
30124002. Every fit starts from the same weights and fresh AdamW state.
Use 1,800 updates with 1,260 option, 270 reading and 270 language
batches per fit. Keep clipping at 1.0, warmup over 100 steps and cosine
decay to 10% of peak. Monitor all 10,800 updates. Use the same 128
development probes at 600 and 1,200 for diagnostics only. Score only
the final endpoint on the full development set.

Report paired overall and choice accuracy changes for each seed with
10,000 bootstrap resamples within source. Report reading, generation,
length limits, training costs and differences versus the shared start.
Call a change promising for further study only if both seeds improve
overall and retain at least as many correct choices and spans as their
matched control. Assess retention against the shared start separately.
These exploratory intervals do not account for multiple comparisons or
selection on familiar development data. No transfer or parity claims.

Use one supervised run capped at 2,700 seconds for all training and
inference with mains power, PowerWatch, GPU lease, memory guards,
STOP handling and light monitoring. No retries, extensions, intermediate
checkpoint selection, combination of interventions or model adoption.
