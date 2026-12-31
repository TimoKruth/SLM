# Active-row speed comparison closed before launch

31 December 2026, 19:05 CET · [Protocol](PROTOCOL.md)

**Unstarted.** The preceding position campaign was still open and
resting for battery recovery at the last possible start. Its deadline
and exclusive lease remained in effect. By 19:05 the 1,200-second
budget no longer fit before 19:25 including the launch reserve. No
packing plan, authorization, measured batches, timing or peak memory
measurement exists. The local run directory contains only STOP.

The [optional implementation](../../fastcycle/packed_prefix.py) groups
active continuations by their exact parent and token. It is suitable
only for independent row-wise heads. The [synthetic tests](../../tests/test_packing.py)
check output equivalence on tiny random networks, equal and differing
histories, row accounting, context, cancellation and stopping. They
give no evidence of real checkpoint equivalence, throughput or memory
savings. The existing shared decoder remains the verified path for
earlier paired studies. Any future measurement requires a new protocol,
registration, unused directory, budget and admission checks.
