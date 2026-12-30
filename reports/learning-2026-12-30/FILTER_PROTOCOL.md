# Separating cleaning from sampling

The first study found losses from a combined data policy. This exploratory
follow-up adds the missing intermediate step with two matched fits. It was
designed after the original results and the merge selection were known,
before scoring the separate internal comparison. No result can change
that selection or use the new panel.

1. Raw, already measured, samples unfiltered records by shuffled queue.
2. Filter keeps the same shuffled queue policy and applies the complete
   Clean record filters. The eligible set changes. This also changes the
   shuffle and reuse of surviving records.
3. Clean, already measured, adds group and label interleaving to Filter.

Recreate the original source and padded width schedule, queue seeds,
per-slot permutation seeds, and 1,920 factual records in their exact
order. Reconstruct the earlier Raw and Clean batches alongside Filter
and check their arrays against the frozen inputs. Use only the original
train reservoir. Preserve each original seed, the shared starting weights,
eight frozen blocks, optimizer, 3,200 updates and 800-step recovery
snapshots. Only the final endpoint is scored on the same 1,021 development
questions and 288 probes. Never select from intermediate states.

Report Filter minus Raw and Clean minus Filter on choices and overall,
with wins, losses and paired intervals within source. Report group counts,
length stops, route results, training costs and any seed disagreement.
The two contrasts describe this particular order of interventions.
They cannot isolate individual rules or the interaction between filters
and queues. No use of confirmation or retired evaluations. No adoption.
One supervised attempt of up to 1,000 seconds ending by 21:00 CET.
No retries or extensions.
