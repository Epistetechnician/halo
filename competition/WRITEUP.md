# Continual RL Without Collapse: Nullspace-Projected Post-Training of Inkling-2-Mini

*White Circle Halo Competition — ft-inkling track*

## The problem

Post-training a language model on a narrow specialist domain is supposed to cost you: catastrophic forgetting of general ability is the accepted tax. The standard mitigations — data mixing, replay buffers, tiny learning rates — are kludges that trade one capability against another. We asked whether the failure is instead **geometric**: unconstrained gradient updates drift into directions that overwrite prior capabilities, and if you constrain the update direction, the tradeoff disappears.

## What we did

We post-trained `thinkingmachines/Inkling-2-Mini` for GPU kernel synthesis — a task the base model completely fails — using execution-verified reinforcement learning (GRPO with compile + numerical correctness + benchmarked speedup as reward), in two arms identical in every respect except one: the optimizer.

- **NullSpaceEchelon**: each LoRA update is projected onto the nullspace of a replay-activation basis captured across all three looped passes of Inkling's looped architecture (240/240 layer bindings). The update cannot move the model's behavior on general-domain activations — by construction.
- **AdamW control**: identical data, steps, seed, adapter initialization — no projection.

## Results (single-command reproducible, base vs final)

| | NullSpaceEchelon | AdamW control | Base model |
|---|---:|---:|---:|
| Held-out kernels correct | **6/12** (5 fast, mean **5.73×**) | **0/12 — collapse** | 0/12 |
| Fresh unseen kernels correct+fast | **4/8** (mean 3.75×) | 0/8 | 0/8 |
| MBPP pass@1 | **75.0%** (↑ from 50.0%) | **12.5%** (destroyed) | 50.0% |
| GSM8K | **84.4%** (↑ from 78.1%) | — | 78.1% |

The AdamW arm did not merely learn less — it degenerated mid-training: kernel synthesis collapsed to zero and general coding ability fell to a quarter of the base model. NullSpaceEchelon, in the identical setup, improved every measured axis at once.

## Speed is part of the story

Post-training speed is not tokens/sec (a LoRA cannot change that) — it is **tokens-to-correct-solution**:

- Base model: never terminates. Every kernel attempt burns the full 1024-token budget in circular self-reasoning and produces no runnable code. Effective speed on the task: **zero**.
- Final model: concise, correct solutions in **491–840 tokens** (mean ~660), zero truncation — each one a verified kernel running on average **5.73× faster** than the PyTorch reference.

Shorter correct outputs also mean higher serving throughput per GPU in production. The capability gain and the efficiency gain are the same artifact.

## Why the rounds compound

Because nothing is forgotten, RL rounds stack: round v2 → v3 alone improved held-out correctness 5→7 and fresh-unseen generalization 50%→75% in training-time measurements. Specialist training stops being a tradeoff and becomes pure accumulation — a continual-learning flywheel. A second arm applying the same method to compositional text-to-SQL continual training shows the same direction (nullspace 0.672 vs AdamW 0.613 execution accuracy), indicating the mechanism transfers beyond kernels.

## Honest scope

One seed, one model family, 12-step GRPO rounds, small eval suites (12+8 synthetic kernel operators, 32/16 GSM8K/MBPP probe items). The claim proven here is narrow and strong: **in this setting, nullspace-projected updates are the difference between continual RL that compounds capability and standard RL that collapses it** — with single-variable causal evidence. Generalizing across models, tasks, and scales is future work.

## Reproduce

```
python ft-inkling/eval.py --mode both --report_to none
```

Runs base vs final on one GPU in ~28 minutes including model download (fits the 30-minute judge budget). Adapter: `Episte/inkling2-mini-kernel-nullspace`; data: `Episte/inkling2-kernel-rlvr-data`; eval suites: `Episte/inkling2-kernel-eval`. All harness-canonical numbers in `competition/submission.yaml`.
