# Internal replication on additional groups

The paired reading diagnostic and the standard development suite informed
development. This sample tests whether an effect persists on different
groups from the same benchmark pool. It is an internal replication, with
familiar formats and possible historical reuse. It cannot establish
independent out-of-domain generalization or official benchmark performance.

## Draw and seal

Use system entropy once after freezing the sampler. Select up to 16 records
per scorable source from Fresh47 development records. Require a distinct
group per item. Exclude all standard development groups, pilot items, the
paired reading passages, all training and confirmation groups, normalized
duplicate prompts and matching normalized passage bodies. Check source
provenance and the frozen scorer's ability to parse the stored reference.
Require room for 256 output tokens under the original 1,024-token context.
Do not filter on answers from any model. Keep the seed, examples, answers
and individual responses local. Seal a request-only file separately.

## Fixed systems

One shared user request per item, in the same order, ending with a common
one-line answer instruction. Native SLM adapters consume that instruction
and pass the original task to the model. Ollama uses its own chat template
with the entire request. No sampling or thinking mode. Allow 256 tokens and
at most 240 seconds per response. No demonstrations, tools or retrieval.

1. September greedy.
2. September with mean conditional answer log likelihood over parseable
   options and labels. Keep greedy responses elsewhere.
3. Joint model with causal decoding only.
4. Joint model with the predetermined two-order option rule, passage spans
   and its own causal fallback.
5. Where time and admission permit, separate local Qwen 3.8 27B and Qwen 4
   35B-A3B reference runs, each on the complete panel. Lock participating
   systems before generation and report unstarted or incomplete arms.

## Analysis

Complete and audit all selected passes before opening the answer key. Withhold
the full comparison if a pass is incomplete. Score the same bare answer or
unambiguous final line with the frozen development policy for all systems,
counting length stops as misses. Report accuracy, group and family coverage,
paired gains and losses and a descriptive 95% paired bootstrap interval from
10,000 resamples within source. The primary comparison is routed joint versus
September likelihood, which controls for the benefit of exposing the available
answer set. Also compare both direct generators. Keep every result, including
regressions. Never select weights on these items. Retire this sample after use.
