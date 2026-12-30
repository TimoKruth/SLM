# Development selection for a single fresh comparison

The [selection rule](SELECTION.md) picked **Raw mean with Dual**.
It averaged the two original-data endpoints with equal weight. On
1,021 reused development questions it gained seven correct answers
over the shared start, with 28 wins and 21 losses. The paired change
was +0.69 percentage points, with a 95% within-source bootstrap interval
of −0.69 to +1.96 points. Selection from nine readouts adds uncertainty.

| Network | Dual | Balanced | Calibrated | Passage hits /141 | Generated hits /157 | Length stops |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Shared start | 434 | 429 | 429 | 50 | 21 | 33 |
| Two Raw endpoints | 441 | 439 | 437 | 50 | 23 | 1 |
| All eight endpoints | 434 | 428 | 430 | 46 | 22 | 0 |

All totals are out of 1,021. Only the 723 choices change across columns
within a network. The three policies require 1,446, 3,740 and 4,616
option-order evaluations respectively. The two more expensive policies
lost correct answers on all three networks. The three Raw policies met
the required choice, span and length thresholds. Only Dual had the
highest total. The all-fit mean lost four passage hits.

One shared diagnostic pass per network reused option scores across the
three policies and the same 298 non-choice answers. The audit reconstructed
both FP32 parameter averages, checked the copied frozen tensors and
reproduced all 723 original choices and the complete shared hit vector.
These are three networks, each of 97,539,072 parameters. Each policy
uses only one network at inference.

The [aggregate](merge.json) includes paired differences, family and
source results, choice costs and the fixed candidate. Total elapsed time
was 235.147 of 900 seconds, with all 16 PowerWatch samples on mains and
normal thermals. The selected candidate was frozen before drawing the
[new internal sample](PANEL_PROTOCOL.md). Training follow-ups are
development only and cannot alter the selection.
