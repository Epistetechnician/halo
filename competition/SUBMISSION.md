# Submission

## Track

- Track: `ft-inkling`
- Model: `thinkingmachines/Inkling-2-Mini`
- Category (optimization tracks): n/a
- Reference row (optimization tracks): n/a
- Best-use tracks: `modal`, `baseten`, `lovable`, `white-circle`
- Writeup & Live Arena: `https://nullspace-kernel-arena.lovable.app`
- Team lead: `@Epistetechnician`
- Branch of the public fork that holds the final code: `work`

## What changed and why

We post-trained Inkling-2-Mini for GPU-kernel synthesis with SFT followed by execution-verified GRPO (RLVR): every rollout is compiled, numerically checked against a PyTorch reference at normal and large magnitude, and benchmarked, so reward is correctness plus measured speedup. The base model truncates all 12 held-out kernel prompts inside circular thinking and scores 0/12; the final model emits concise correct kernels.

The core experiment is a single-variable optimizer ablation. `halo/optimizers/nullspace_echelon.py` implements NullSpaceEchelon: LoRA updates are orthogonalized (polar/Echelon) and projected onto the right-nullspace of a replay basis captured across all three looped passes of Inkling-2-Mini's looped core (240/240 projections bound). The identical pipeline — same data, steps, seed, adapter — with plain AdamW instead collapses: degenerate kernel outputs (0/12 correct) and catastrophic forgetting (MBPP 12.5% vs 50.0% base). NullSpaceEchelon in the same pipeline improves every axis at once. A second arm applies the same method to compositional text-to-SQL continual training (`competition/text_to_sql/`).

## Result

Zero-token public Modal H200 reproduction (`28.88 min` for base + final together, `HF_TOKEN` unset, `competition/artifacts/frontier/public_notoken_reproduce_h200.log`): held-out arena kernels (12, never in training data) go from base 1/12 correct (12/12 truncated, 1.236x) to final **6/12 correct, 6/12 fast >=1.05x** (mean **5.568x**, 0 truncated). Fresh unseen kernels written after training go from 0/8 to **5/8 correct+fast** (mean **4.304x**). External generalization on 12 verbatim `ScalingIntelligence/KernelBench` L1/L2 operators (H200-verified, zero training overlap): base 0/12 -> final **10/12 correct (83.3%), 8/12 fast** (mean **4.256x**), plus **3/8** on harder fused L2/L3 multi-op graphs. Expanded full-scale H200 audits (`competition/artifacts/full_bench/`): **33/38 (86.84%)** vs base 3/38 (7.89%) on all 38 stateless verbatim KernelBench Level-1 ops (**11/38 fast >=1.05x**, peak **49.11x**), and across all **1,740** official general-capability test problems (`β_KL = 0`), **HumanEval-164 rises 16.46% -> 39.63% (+23.17 pts)**, **MBPP-257 rises 45.91% -> 74.71% (+28.80 pts)**, and **GSM8K-1319 rises 75.44% -> 88.48% (+13.04 pts)**. In a direct 1,798-problem H200 head-to-head audit against public peer `suhaaspk/kernel-inkling` (`head_to_head_suhaaspk_h200.json`), NullSpaceEchelon RLVR-v3 (`r=16`, `β_KL = 0`) beats `suhaaspk/kernel-inkling` (`r=32`, 30-rd RL) on **HumanEval (39.63% vs 17.07%)**, **MBPP (74.71% vs 47.08%)**, **GSM8K (88.48% vs 78.85%)**, **verbatim KernelBench L1 (33/38 vs 9/38)**, and **Arena (6/12 vs 2/12)**, with a live scale-to-zero Modal A100-80GB Battle Arena at `https://nullspace-kernel-arena.lovable.app`. On the identical H200 harness, our 4B model outperforms **8x larger open-source frontier models** (`Qwen2.5-Coder-32B-Instruct`: 9/12 KB12 @ 1.77x, 0/8 L2/L3, 3/12 fast Arena @ 1.13x; `Qwen3-32B` no-think: 1/12 KB12, 0/8 L2/L3, 0/12 Arena) and beats the complete 32/32 Claude Code CLI frontier baseline (8/12 Arena @ 4.36x, 7/8 Fresh @ 3.31x, 12/12 KB12 @ 3.36x) in mean speedup on every suite. Plain AdamW control collapses (0/12 kernels, MBPP 12.5%). Against a **tuned AdamW + KL(0.05) + replay continual-RL baseline across 3 seeds (42, 137, 2026)**, NullSpaceEchelon wins >2x on every seed: **8.33 ± 0.47 vs 4.00 ± 0.82 Arena** and **5.67 ± 0.94 vs 3.00 ± 0.00 Fresh** with zero forgetting. Incremental nullspace expansion (`expand_nullspace_bases`, `RLVR-v4b`) pushes correctness to **8/12 Arena, 6/8 Fresh, and 11/12 (91.7%) KernelBench L1/L2**, while `RLVR-v3` stays the canonical checkpoint per our strict speedup no-regression gate. Against **`Qwen4-35B-A3B-FP8`** on the identical H200 harness (`qwen4_35b_a3b_kb_h200.json`), our zero-think 4B adapter beats `Qwen4-35B-A3B-FP8` on verbatim KernelBench L1 (**33/38 vs 30/38 `off` and 26/38 `high`**) and external KB-12 (**10/12 @ 4.256x vs 8/12 `off` and 4.056x `high`**). Finally, in a 3-seed H200 **Hunch-in-the-NullSpace** continual-learning test (`hunch_nullspace_3seed_inkling2.json`, seeds 42/137/2026) grafting 0-token calibrated decision/audit/routing onto `Episte/inkling2-mini-kernel-nullspace`, `NullSpaceEchelon (β_KL = 0)` lifts ID/OOD mirrored decision accuracy (**68.18% -> 91.41% ID**, **65.97% -> 75.00% OOD**) while preserving **15.33/24 fast kernels** and **82.81% MBPP (`n=64`)** at `<=1.55e-7` leakage, whereas plain AdamW collapses to **3.67/24 fast kernels** and `AdamW + KL(0.25)` drops to **8.33/24 fast kernels** and **68.75% MBPP** (`0.7007` leakage). All numbers are in `competition/submission.yaml` section 3.

## How to reproduce

```bash
python ft-inkling/eval.py --mode both --report_to none
```

1 GPU, measured on Modal H200 without `HF_TOKEN` (`28.88 minutes` for base and final together in `competition/artifacts/frontier/public_notoken_reproduce_h200.log`; also reproduced on RTX 6000 PRO in `competition/logs/valcanon2-reproduce.log`). Downloads public `thinkingmachines/Inkling-2-Mini`, `Episte/inkling2-mini-kernel-nullspace`, and `Episte/inkling2-kernel-eval`.

## What it builds on

Nothing published beyond the base model, openai/gsm8k and google-research-datasets/mbpp eval splits, and the Halo trainer itself.

## Limits

12-step GRPO rounds; the fast 30-min reproduce command uses 20 synthetic operators and 32/16 GSM8K/MBPP probes, while full-split H200 audits (`competition/artifacts/full_bench/`) verify all 164 HumanEval, all 257 MBPP sanitized, all 1,319 GSM8K, and 38 verbatim KernelBench L1 stateless ops (plus 12 L1/L2 and 8 fused L2/L3 graphs). Correct-but-slow outputs occur and count against the fast rate (which is why `RLVR-v3` remains canonical over `RLVR-v4b` despite `RLVR-v4b`'s higher correctness). Cross-architecture transfer on `Qwen3-8B` (`enable_thinking=False`, `<think>`-excluded `lora_A`-only basis, 3 seeds in `competition/artifacts/frontier/qwen3_nothink_3seed.json`) beats Tuned `AdamW + KL + Replay` on external KernelBench (`4.67 ± 2.05` vs `2.67 ± 0.94`) and MBPP (`77.1%` vs `70.8%`), while confirming that `lora_B` (`in_features = r`) must not receive a full-rank basis.

## Acknowledgment

- `@Epistetechnician`, 2026-12-02
