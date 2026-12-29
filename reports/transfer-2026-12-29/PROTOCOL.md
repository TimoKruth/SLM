# Single-use paired transfer exam

Run after the transfer recipe is locked. The independent panel consists of
520 newly assembled private user prompts, 20 two-question groups per family.
Each group has two different answers. Group members appear in a randomized
order among the other tasks. In nine families, both questions have the same
four options. Correct positions are balanced within each family. Four families
require a name or integer. No filtering by model behavior. Draw the private
seed from system entropy after freezing the generator. Check normalized prompt
and stem collisions against the full Fresh47 train, development and confirmation
records. Abort on collision. The five association banks use authored facts and
distractors. The eight other families use randomized situations. This is a new
synthetic test of short answers, not a population sample or official benchmark.
Facts may be known. Template dependence, common distractors and model pretraining
preclude claims of semantic independence. Program tracing, selecting summaries,
basic health knowledge and short multilingual extraction are narrow proxies.

## Locked conditions

- Original September SLM, its existing opt-in assisted system, final direct
  transfer SLM, local qwen3.8:27b and qwen4:35b-a3b-q4_K_M. One pass each.
  Same visible text and order, no demonstrations, greedy or temperature zero,
  no thinking channel, at most 256 generated tokens and 240 seconds per item.
  Native tokenizers, wrappers and runtime capacities differ. Every question
  must fit the SLM with the full allowance. The assisted system alone converts
  the final instruction to its existing contract, strips that contract for its
  internal model, ranks presented choices and may use its frozen train-only
  evidence and calculators. Count actual helper calls separately.
- Separate hard caps including startup and verification. 20 minutes combined for
  the three SLM passes and a candidate development diagnostic. 60 minutes for
  each Qwen. Never retry a started run, extend it or promote weights. Keep
  light monitoring, mains, PowerWatch, memory admission, STOP and GPU lease.
- The prediction journals contain no keys or group labels. Require five
  complete, audited journals against the same sealed prompt hash before scoring.
  Count output truncation as a miss. Accept a bare answer or one unambiguous
  final answer line, case and whitespace normalized. Accept exactly the letter,
  option text, or matching letter and text for choices. Accept numerically equal
  numbers. Never search inside explanations for the reference.
- Compare correct answers and complete pairs. Report wins and losses relative
  to the original and a descriptive 95% paired bootstrap interval resampling
  groups within families. Primary comparison is the final direct SLM against
  the original. Secondary comparisons measure the whole assisted system and
  the references. No selection by exam scores. Treat this panel and related
  resamplings as spent after disclosure. Use a new independent design next time.
- The separate development diagnostic compares the candidate on the 1,021
  scored nonpilot items to saved September answers using the same original
  prompts, 256-token limit and development grader. No pilot predictions.
