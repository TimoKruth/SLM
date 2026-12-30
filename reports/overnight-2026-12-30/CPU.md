# Local interface and CPU costs

A separate interface check used 12 synthetic requests, four each for
selection, reading and ordinary generation. It included non-ASCII text,
different lengths and a choice set with eight options. It used no scored
benchmark items and made no accuracy measurement.

For each of FP32 and 8-bit weights, with and without the short-answer
adapter, the CPU and GPU returned identical JSON records on the local
Mac. The 48 paired records included the same status, generated text,
token count and route. Both adapter configurations produced two empty
answers out of the four ordinary requests. Plain generation returned
text on all four. An empty response stays visible. There is no automatic
second attempt.

## Expand once at load time

The CPU was slow when operating directly on the compressed matrices.
An optional path unpacks the stored affine weights into FP32 before
applying the same model. The numerical values still reflect quantization.
The option applies to CPU inference only. No weights are saved or adopted.

The table reports two cold process invocations per condition with the
same 12 inputs and `--packed`. Each includes process startup, integrity
checks, model preparation, generation and JSON output. Within each profile
the second comparison reversed the order of the first. Peak resident
memory is the larger of the two macOS measurements.

| 8-bit file | CPU arithmetic | Elapsed seconds | Peak MiB | Matched records |
| --- | --- | ---: | ---: | ---: |
| Shared | Compressed | 8.9161, 8.9302 | 287.59 | 24/24 |
| Shared | Expanded | 0.8187, 0.9444 | 725.80 | 24/24 |
| Short answers | Compressed | 8.5069, 8.5078 | 262.31 | 24/24 |
| Short answers | Expanded | 0.6000, 0.5740 | 708.05 | 24/24 |

Every result matched the original compressed CPU smoke output for that
profile, including the empty answers. The observed mean time ratios were
10.1× and 14.5×. This tiny batch is too small to predict general CPU
throughput. Different sequences can produce different rounding and
token choices. Synthetic numerical tests cover the 4-bit and 8-bit
transformations, including the tied input and output embedding. Only
8-bit files were timed here.

The plain 8-bit package totals 110,942,062 bytes. The short-answer package
totals 113,796,272 bytes. Both include the tokenizer and manifest. A clean
source export with no local data directory or training runs loaded the
short-answer bundle by absolute path and exercised all three response
methods, including an explicit empty reply. A 12-row window reproduced
the original three-row batch four times. Oversized input, precision
mismatch and an overlong passage were rejected.
