# Short-answer adapter for the residual generation route

The 157 development items without options or a supported passage produced
21 correct answers and 33 length stops with the shared model. Test concise
generation separately. Use the same frozen shared endpoint with rank-16
residual matrices for attention QKV, attention output and MLP down projections
in its last six layers. Only 712,704 coefficients are trainable. The reading
and choice paths keep their unmodified model and recorded predictions.

One 1,800-second cap for 4,800 updates of eight examples with up to 256
tokens each and subsequent evaluation. AdamW peak rate 0.0002, warmup over
200 updates, cosine decay to 10%, unit norm clipping. Balance six original
training sources. Use the existing final-answer extractor on arithmetic,
keep single-line labels and answers elsewhere, and exclude held groups and
original or transformed held pairs. Short eligible examples may repeat.

After training, evaluate the fixed endpoint on all 157 questions with the
original prompts, scorer and 256-token answer budget. Compare correct counts
first, then length stops and generated token counts. This follow-up is
development-only. No use of the newly retired replication questions, no
automatic retry, no replacement of the earlier model or its reported scores.
