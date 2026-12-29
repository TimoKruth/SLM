# A bounded question adapter for the 97.54M September checkpoint

The target is 20 correct under the original December grader on exactly
the 43 internally graded pilot items. Retain the nine external items.
Process every original pilot request once, followed by the remaining
1,021 internally graded development questions. Freeze the complete
request strings without task IDs, references, grades or source fields
for the worker. Compare hashes and order during replay. No confirmation.

The system consumes the unmodified pilot requests. Internally it parses
the formatting suffix, sends the question through the native training
interface, and renders answers with the requested marker. Score visible
lettered or numbered options by mean log probability including EOS. Keep
the requested option label when specified, even if a text-only reference
rejects it. Otherwise use greedy decoding, up to 256 steps and within
the remaining context under the longer input. Report this unassisted
adapter separately. This changes what the network sees, so do not equate
it to passing the full instructions directly into the decoder.

For the assisted configuration, try two-column table statistics, integral
polygon perimeter calculation, single-year extraction for temporal
question prefixes and nearest training-question retrieval. Compute the
year-prefix frequencies and lexical index from the original TyDiQA and
TriviaQA training partitions only. No external model or online lookup.
Record both answers before any grading, even when the helper disagrees.
Compare on all scored questions. Do not select per-item winners.

This is development work. Past scores and some pilot question formats
were inspected during design. The remaining development set informed
helper checks and is also not a blind test. Keep the model, graders,
pilot identities, denominators and confirmation data unchanged.
One 900-second run with 240 seconds per question, the shared GPU lease,
AC, PowerWatch, memory guards, light monitoring and STOP. No automatic
retries, extensions, training or default model change.
