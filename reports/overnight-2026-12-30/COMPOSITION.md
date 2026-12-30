# Check the deployed combination end to end

Test four development configurations without retraining or choosing any
weights. Use FP32 and 8-bit backbones, each with the short-answer adapter
only and with both separately trained adapters. Keep passage scoring
unchanged. Apply the consistency residuals only when scoring answer sets.
Apply the concise-answer residuals only to free generation. Attach them as
two separate views of the original shared parameters. Never add them to
each other or merge residuals into the base weights.

Run the same 1,021 nonpilot development tasks and 448 passage questions
once for each configuration. Use the existing batches of eight with
identical prompt order, output limits, grading and stop policy. Compare
against the corresponding unadapted compact-study journals. Verify that
answers outside the intended routes are identical and compare FP32
adapter decisions to the individually measured serial runs. Time each
pass including tokenization and rendering. Budget 420 seconds total.
No tuning on the retired panel, no retry and no change of default.
