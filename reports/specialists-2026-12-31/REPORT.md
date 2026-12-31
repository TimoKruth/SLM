# Specialist comparison closed during preparation

31 December 2026, 14:21–14:22 CET. The [registered draw](PROTOCOL.md)
failed the joint sample and source requirement with `Panel too small`.
The input freeze exists. The check preceded saving the seed, requests and
sealed records. There is no recoverable draw count. No model was fitted,
no inference was run and no policy was graded. STOP is present. No redraw.

## Post-hoc capacity check

At 14:23 CET a separate [inventory](capacity.json) explained why no
seed could satisfy the source requirement. Of 19 represented sources,
only nine had eligible groups after the split, prior-use, overlap,
format and input-length filters. At most 1,447 groups could be drawn
under the quota of 200 per source. Six sources could contribute up to
200 each, with ANLI at most 128, BoolQ 74 and MRPC 45. Even a draw with
800 or more items would miss the minimum of ten sources.

These are ceilings before answer support and deduplication between
selected prompts and passages. They cannot reconstruct the failed draw.
The check uses no scoring keys or predictions. Keep the remaining
two- and three-option population in this frame out of independent
comparisons because the attempted draw cannot be identified precisely.
The smaller-choice observation from the [screen](../lexical-2026-12-31/REPORT.md)
remains exploratory.

For new designs, count eligible groups before generating any seed.
Use `tools.choice_capacity.preflight` on a source ledger with exhaustive
row counts and per-source group ceilings. Keep all draw-time checks.
Passing the preflight alone does not establish feasibility. The portable
command checks arithmetic. Local replay rescans private inputs without
generating a draw.

```sh
python3 -S -m tools.choice_capacity
.venv/bin/python -m tools.choice_capacity --replay
```
