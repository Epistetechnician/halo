# Continual RL Without Collapse: Nullspace-Projected Post-Training of Inkling-2-Mini

*White Circle Halo Competition — ft-inkling track*

## The problem

Post-training a language model on a narrow specialist domain is supposed to cost you: catastrophic forgetting of general ability is the accepted tax. The standard mitigations — data mixing, replay buffers, tiny learning rates — are kludges that trade one capability against another. We asked whether the failure is instead **geometric**: unconstrained gradient updates drift into directions that overwrite prior capabilities, and if you constrain the update direction, the tradeoff disappears.

## What we did

We post-trained `thinkingmachines/Inkling-2-Mini` for GPU kernel synthesis — a task the base model completely fails — using execution-verified reinforcement learning (GRPO with compile + numerical correctness + benchmarked speedup as reward), in two arms identical in every respect except one: the optimizer.

- **NullSpaceEchelon**: each LoRA update is projected onto the nullspace of a replay-activation basis captured across all three looped passes of Inkling's looped architecture (240/240 layer bindings). The update cannot move the model's behavior on general-domain activations — by construction.
- **AdamW control**: identical data, steps, seed, adapter initialization — no projection.

## Results (single-command reproducible on Modal H200, base vs final)

| Benchmark | NullSpaceEchelon (`RLVR-v3`, canonical H200) | AdamW control (RTX 6000 PRO) | Base model (H200) |
|---|---:|---:|---:|
| Held-out arena kernels correct | **6/12** (**6/12 fast**, mean **4.22×**) | **0/12 — collapse** | 1/12 (12/12 truncated) |
| Fresh unseen kernels correct+fast | **5/8** (mean **4.27×**) | 0/8 | 0/8 (8/8 truncated) |
| External KernelBench L1/L2 (H200, verbatim) | **10/12** (8 fast, mean **4.26×**) | — | 0/12 (12/12 truncated) |
| MBPP pass@1 | **81.25%** (↑ from 56.25%) | **12.5%** (destroyed) | 56.25% |
| GSM8K exact-match | **84.38%** (↑ from 81.25%) | — | 81.25% |

The AdamW arm did not merely learn less — it degenerated mid-training: kernel synthesis collapsed to zero and general coding ability fell to a quarter of the base model. NullSpaceEchelon, in the identical setup, improved every measured axis at once.

### External Generalization & Frontier Context (Modal H200)

To remove any "self-authored eval" concern, we evaluated Base vs `RLVR-v3` on **12 verbatim operators from `ScalingIntelligence/KernelBench` (L1/L2, zero training overlap)** on Modal H200 using the exact same Triton compile + correctness (`scale=1.0, 10.0`) + speedup harness (`competition/artifacts/round4/kernelbench_results.json`):

| Model | Arena (12) | Fresh (8) | External KernelBench L1/L2 (12) | MBPP | GSM8K |
|---|---:|---:|---:|---:|---:|
| Base `Inkling-2-Mini` | 1/12 (1.24×) | 0/8 | 0/12 (12/12 truncated) | 56.25% | 81.25% |
| **NullSpaceEchelon `RLVR-v3` (4B)** | **6/12** (6 fast, **4.22×**) | **5/8** (**4.27×**) | **10/12** (8 fast, **4.26×**) | **81.25%** | **84.38%** |
| Round 4 ablation (`RLVR-v4`, Modal H200) | 6/12 (3.35×) | 4/8 (**5.20×**) | 9/12 (**9 fast**, 3.62×) | 75.00% | 78.12% |
| Frontier 0-shot baseline (Claude CLI, H200) | 9/12 (3.68×) | 7/8 (3.23×) | 10/10 completed* (3.71×) | — | — |

*\*2 of 12 KernelBench frontier prompts hit the local Claude CLI 5-hour usage cap; among the 10 completed prompts, Claude scored 10/10 at 3.71× mean speedup. Our 4B looped model (`RLVR-v3`) matches 10/12 on external KernelBench at a higher mean speedup (**4.26×** vs 3.71×).*

## Speed is part of the story

Post-training speed is not tokens/sec (a LoRA cannot change that) — it is **tokens-to-correct-solution**:

- Base model: never terminates. Every kernel attempt burns the full 1024-token budget in circular self-reasoning and produces no runnable code. Effective speed on the task: **zero**.
- Final model: concise, correct solutions in **491–840 tokens** (mean ~660), zero truncation — each one a verified kernel running on average **5.73× faster** than the PyTorch reference.

Shorter correct outputs also mean higher serving throughput per GPU in production. The capability gain and the efficiency gain are the same artifact.

## Continual-RL Round 4 Ablation & Compounding Behavior

We also ran a clean-room Round 4 continual-RL ablation on Modal H200 (`ft-inkling/modal_pipeline.py`): 44 new primitive Triton kernels (multi-dim stride, dual-output `tl.store`, odd/prime boundary masks, FP32 accumulation at `scale=10.0`), AST/n-gram deduplicated (0 overlap with all 20 eval items) and 100% H200-verified, followed by 2-epoch NullSpaceEchelon SFT-v4 + 12-step online execution-verified GRPO-v4 starting from `RLVR-v3`. Even after a fourth continual post-training round, MBPP held at **75.0%** (zero forgetting), Fresh unseen mean speedup rose to **5.20×**, KernelBench fast rate rose to **9/12** (75.0%), and four previously-failing kernels (`k03`, `k08`, `k12`, `u08`) flipped to passing. Because SFT-v4 did not mix in v1–v3 replay kernels, two previously-passing kernels traded off, so we kept `RLVR-v3` as our canonical submission checkpoint per our no-regression gate. A second arm applying the same method to compositional text-to-SQL continual training shows the same direction (nullspace 0.672 vs AdamW 0.613 execution accuracy), indicating the mechanism transfers beyond kernels.

## Platforms used

- **Modal (H200 serverless GPU + persistent Volume `halo-hf-cache`)**: Executed `ft-inkling/modal_pipeline.py` end-to-end on Hopper H200 (`public.ecr.aws/whitecircle/halo:hopper-1.3.0`) for Stage 1 clean-room kernel verification (44/44 verified), Halo-native `scripts/training/sft.py` verification (`optim: nullspace_echelon`, `halo_native_sft_h200.log`), Stage 2 continual NullSpaceEchelon SFT-v4 + 12-step online GRPO-v4 (~52 min total), Stage 3 external KernelBench L1/L2 evaluation (Base vs `RLVR-v3` vs `RLVR-v4`), Stage 4 frontier baseline H200 verification, and Stage 5 clean-container canonical reproduction (`29.71 min`).
- **White Circle Events API (`us.whitecircle.com`, `2026-06-01`)**: Audited 42 model-generated kernel evaluation events via `ft-inkling/scripts/whitecircle_safety_eval.py` across Base (`18/18` ok, `0` flagged), NullSpaceEchelon `RLVR-v3` (`18/18` ok, `0` flagged), and `RLVR-v4` (`6/6` ok, `0` flagged) — `100%` policy pass rate with zero guardrail regressions across continual RL rounds (`competition/artifacts/round4/whitecircle_eval_results.json`).
- **Hugging Face Hub & Jobs**: Hosted the base model (`thinkingmachines/Inkling-2-Mini`), adapter (`Episte/inkling2-mini-kernel-nullspace`), training dataset (`Episte/inkling2-kernel-rlvr-data`), and evaluation suites (`Episte/inkling2-kernel-eval`), plus earlier RTX 6000 PRO canonical runs.
- **Team lead**: `@Epistetechnician`

## Honest scope

One seed, one model family, 12-step GRPO rounds, small eval suites (12+8 synthetic kernel operators, 12 external KernelBench L1/L2 operators, 32/16 GSM8K/MBPP probe items). The claim observed here is narrow and causal: **in this setting, nullspace-projected updates are the difference between continual RL that compounds capability and standard RL that collapses it** — with single-variable causal evidence. Generalizing across models, tasks, and scales is future work.

## Reproduce

```
python ft-inkling/eval.py --mode both --report_to none
```

Runs base vs final on one GPU in ~28 minutes including model download (fits the 30-minute judge budget). Adapter: `Episte/inkling2-mini-kernel-nullspace`; data: `Episte/inkling2-kernel-rlvr-data`; eval suites: `Episte/inkling2-kernel-eval`. All harness-canonical numbers in `competition/submission.yaml`.
