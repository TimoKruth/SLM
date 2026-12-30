# Adapter evaluation record

## Before inference on the additional groups

The [protocol](LOCKED_ADAPTERS.md) and executable were both fixed at
`9b22069` before the draw. Preparation at 05:41–05:42 CET produced
816 distinct groups, with 496 ordinary generation prompts from six
sources and 320 option prompts from 20 sources. Only 16 SciQ items met
the generation criteria. Each of the other five generation sources
contributed 96. This targeted mixture differs from the earlier 464-item
comparison. There is no Qwen arm here.

**Order discrepancy recorded before the start.** The executable lists
the 8-bit short-only pass third and the FP32 dual-adapter pass fourth.
The protocol text lists these two in the opposite order. Keep the
original frozen plan and executable order. Each pass loads a fresh
model, uses identical prompt order, and contributes all questions.
The scoring contrasts refer to the named configurations. Avoid timing
comparisons between configurations. The other three positions, primary
comparison, scoring, budgets and retirement rule are unchanged.

Plan SHA256
`c4042d65447c02b6d57115d8fac7364236e04d2060af1fa07f95a3f68ff3cf5d`.
No model selection on this set. On the prior development suite the
[consistency adapter](consistency.json) lost seven correct answers and
increased sensitivity to order. It remains a research control. Only
the short-answer adapter has been exposed as an opt-in CLI option.
