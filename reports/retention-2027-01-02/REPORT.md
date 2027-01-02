# Interrupted teacher experiment, 2 January 2027

**No quality decision.** The controller closed the single authorized attempt
at 10:57:10 CET, 36 minutes 53 seconds after the 10:20:17 start. The
[protocol](PROTOCOL.md) required two complete 1,850-second training
allocations and a final seal. Neither track reached the endpoint. No
ranking answers were graded and the teacher's final weight check was
never reached. Both first-crossing files remain blind.

## Cause and scope

The Mac logged clamshell sleep at 10:54:15, a brief maintenance wake,
then sleep from 10:55:03 until 10:57:09. The controller required a fresh
AC PowerWatch reading and exited when the latest reading was 137.77
seconds old. All 139 readings inside the window reported mains and normal
thermals. The missing interval is unobserved. The battery guard started
at 95%, recorded a minimum and final reading of 94%, and paced on 108
of 198 checks. PowerWatch later recovered. The GPU lease was released.
The original 12:20:17 deadline confers no further permission to run.

## Verified training prefix

| Track | New steps | Counted new tokens | Active seconds | Share | Last saved step, cumulative | Unsaved updates |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 98M | 2,668 | 4,021,803 | 773.401 | 50.0093% | 2,201 | 467 |
| 351M | 821 | 1,362,665 | 773.114 | 49.9907% | 7,467 | 132 |

The last flushed light monitor counted 3,436 steps and its last detailed
event was step 3,435. The per-step journal contains 3,489 records. CPU
replay verified each dispatch under the original time limit, both random
streams, the learning rates and the source and target counters. All four
retained checkpoints passed weight, configuration, AdamW and state checks.
The [aggregate](aggregate.json) records post-stop hashes. They do not
replace a completed endpoint seal. The 600-second file hashes matched
the receipts at steps 2,189 and 7,458 respectively. Neither model reached
1,200 seconds.

The audit verified all 303 frozen inputs against the [preparation
receipt](preparation.json) and plan. STOP remained in place, so the audit
checked the frozen inventory and prompt alignment without repeating
the original draw. Retire all 224 groups, including unused intermediate
and final comparisons. No retry, extension, adoption or continuation
from these partial checkpoints. Keep the original joint 98M and the
qualified [passage](../passage-2027-01-02/REPORT.md) 351M step 6,778
as research parents. The effect of teacher weighting remains unknown.
