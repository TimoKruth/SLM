# Does varied practice survive new question wording?

Use another 240 TriviaQA training records with groups, questions and answer
strings disjoint from the previous 240 repeated facts. Draw from the 1,680
single-presentation records excluded from Repeat. The new adapters start
from the same unmodified shared parent. These records were available in
original training and in the previous single-pass study. This is a new
acquisition diagnostic on familiar data, never a new benchmark.

Keep records with a supported English question opening and a terminal
question mark. Use fixed, deterministic question rewrites. Randomize the
eligible list before taking 240. Do not select by predictions. Score every
record under the original wording, an unseen instruction, the rewritten
question under the original instruction, and both changes together.
Retain the 96 omitted training controls. Use the same exact case and
whitespace normalized answer check and 16-token limit as before.
The rewrites are simple surface transformations with no human validation.
They do not establish reasoning, new knowledge or semantic transfer.

Train the same 712,704-parameter adapters with the same learning rate,
presentation count, optimizer and batch size as the spacing study.
Use two new seeds, with fixed instruction and varied instruction in
opposite order. All fits use globally shuffled rounds. The main contrast
is joint instruction and question change, Varied versus Fixed. Report
original-answer costs and the effect on omitted facts separately.

Cache the outputs of the first six frozen transformer blocks in FP32,
indexed by training question and instruction. No cache crosses fits.
Use the same 8 × 127 token shapes for cached and ordinary training.
Include cache construction in measured training cost. Run two paired
direct controls, one per seed for Varied, reversing direct and cached
order. Compare losses, weight tensors, all answer strings, throughput and
memory. Treat any differences as evidence against exact equivalence.
Do not count implementation controls as independent training seeds.

One supervised attempt up to 1,200 seconds, ending by 21:00 CET, no
retries, extensions, model adoption or use of confirmation questions.
