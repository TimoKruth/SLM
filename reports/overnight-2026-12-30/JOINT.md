# One model for generation, option ranking and passage reading

Train a fresh continuation of the September decoder with two small projections
sharing its entire backbone. A scalar per option and two logits per passage
position add 2,304 parameters, for a total of 97,539,072. For generation all
layers stay causal. Reading and option selection use bidirectional attention
in the upper four layers. No outside weights or teacher responses.

Each of 1,000 shuffled blocks contains nine reading updates, twelve option
updates and six causal language updates. Reuse the frozen **training batches**
of the interrupted reader preparation and the shuffled option study. Neither
their trained weights nor any saved predictions enter this model. Draw 48,000
fresh replay examples from the original 47-source training sampler with
equal family mass, selecting records that fit 256 tokens. Use one unit of
loss per answer on replay. Full contexts up to 1,024 remain eligible for
the two discriminative objectives. Each update uses 2,048 padded positions,
with one position per sequence reserved for the shift on causal batches.

One FP32 AdamW optimizer, learning rate 0.00002, warmup over 500 updates,
cosine decay to 10%, norm clip 1. One fixed 27,000-update endpoint, with
a 10,800-second cap. Rolling snapshots every 1,000 steps are for recovery
only. No automatic retry, extension, adoption or checkpoint selection.

Evaluate the shared model on the fixed 448 paired reading questions and the
1,021 scored nonpilot development tasks. Measure plain causal generation
separately from routing. First apply the visible option parser, then the
free-form reader, then greedy generation for unsupported inputs. Use the
mean option logits across forward and reverse order. Use the published
reader decoding and paired uncertainty protocol. Report the costs of both
modes. Keep the September default. Reserve additional groups for a distinct
internal check with all policies locked before inference.
