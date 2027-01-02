# Math ranking interrupted by loss of mains power

**No quality result.** The single [registered attempt](PROTOCOL.md) ran
from 12:19:33 to 12:28:08 CET on 2 January 2027. The controller stopped
both tracks after 515.233 seconds when macOS reported battery power.
The lease was released. Preserve STOP and both original research parents.
Neither partial checkpoint qualifies for use. No retry or extension.

## Training evidence

| Track | New steps | Counted new tokens | Synchronized seconds | Time share | Last saved step, cumulative |
| --- | ---: | ---: | ---: | ---: | ---: |
| 98M | 615 | 798,409 | 141.101 | 49.8403% | 10 |
| 351M | 171 | 279,821 | 142.005 | 50.1597% | 6,788 |

Both tracks saved after ten updates. The remaining 605 and 161 updates
exist only in the step journal. Neither reached the 300-second periodic
save or the 600-second endpoint. The last light monitor flush counted 669
steps with detailed events through 668. CPU replay checked all 786 journal
records against the original allocation rule, sampling streams, target
counts, learning rates and token counters. The two retained saves passed
configuration, finite weight, AdamW, step and both random state checks.
The [aggregate](aggregate.json) contains post-stop hashes.

The controller sampled mains directly between PowerWatch readings. All
34 readings in the run window showed normal thermals and AC. The last
reading was 12.319 seconds old at shutdown. The next reading and a
separate macOS check showed battery power. Charge displayed 100% while
flow was negative under load. The guard paced 39 of 47 checks. A full
battery percentage cannot establish power availability.

## Interpretation

All 315 frozen inputs matched the [preparation receipt](preparation.json)
and plan. The audit verified the frozen group inventory and request order
without redrawing or opening prediction arrays. No endpoint seal exists.
Zero of 320 questions were graded. Retire all 320 groups. The effect of
training on the gain over answer-only logits is unknown. This study
provides no comparison against Qwen or evidence for adopting either model.
