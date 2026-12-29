# Reading experiment · 29–30 December 2026

Compare two separate extractive readers initialized from Fresh47 checkpoint
0215720. Both receive the question before the full passage. The upper reader
allows the last four layers to look in both directions. The full reader
allows this in all twelve. A new two-output projection predicts the endpoints.
The objective marginalizes over up to eight matched occurrences of each
literal answer. Prediction maximizes summed start and end logits over valid
passage spans of at most 32 tokens, without alternatives or reference lengths.

Each arm trains all weights in FP32 on the same 9,000 batches of 2,048 padded
positions. Uniform source mass per step over six extractive training sources,
then length buckets of 128, 256, 512 or 1,024. Shorter records contribute more
examples per batch. Only literal, exactly token-aligned original training
answers qualify. Reject held groups and exact prompt-answer pairs, and exclude
matching normalized held passage text. No external test or validation data.
AdamW, peak 0.00003 with 300-step warmup and cosine decay to 10%, norm clip 1.
One monitored attempt, 8,100 seconds maximum for both arms combined. No
automatic restart, extension, promotion or intermediate checkpoint selection.

After both finish, compare the two final endpoints to the previously recorded
original on the same 448 development questions, grouped by 224 passages.
Report normalized exact matches, both correct, by source and length, paired
wins and losses and a passage bootstrap stratified by source. Also report
all 1,021 scored nonpilot development tasks with unchanged original answers
outside the reader's supported free-form passage formats. Report routing
coverage. Do not select by source or ID. This is exploratory development
evidence. The pilot, prior synthetic challenge and confirmation remain spent.
