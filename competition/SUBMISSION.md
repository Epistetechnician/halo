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

Zero-token public Modal H200 reproduction (`28.88 min` for base + final together, `HF_TOKEN` unset, `competition/artifacts/frontier/public_notoken_reproduce_h200.log`): held-out arena kernels (12, never in training data) go from base 1/12 correct (12/12 truncated, 1.236x) to final **6/12 correct, 6/12 fast >=1.05x** (mean **5.568x**, 0 truncated). Fresh unseen kernels written after training go from 0/8 to **5/8 correct+fast** (mean **4.304x**). External generalization on 12 verbatim `ScalingIntelligence/KernelBench` L1/L2 operators (H200-verified, zero training overlap): base 0/12 -> final **10/12 correct (83.3%), 8/12 fast** (mean **4.256x**), plus **3/8** on harder fused L2/L3 multi-op graphs. On the identical H200 harness, our 4B model outperforms **8x larger open-source frontier models** (`Qwen2.5-Coder-32B-Instruct`: 9/12 KB12 @ 1.77x, 0/8 L2/L3, 3/12 fast Arena @ 1.13x; `Qwen3-32B` no-think: 1/12 KB12, 0/8 L2/L3, 0/12 Arena) and beats the complete 32/32 Claude Code CLI frontier baseline (8/12 Arena @ 4.36x, 7/8 Fresh @ 3.31x, 12/12 KB12 @ 3.36x) in mean speedup on every suite. General capability improved rather than regressed: MBPP **56.25% -> 81.25%** (+25.0 pts), GSM8K **81.25% -> 84.38%**. Plain AdamW control collapses (0/12 kernels, MBPP 12.5%). Against a **tuned AdamW + KL(0.05) + replay continual-RL baseline across 3 seeds (42, 137, 2026)**, NullSpaceEchelon wins >2x on every seed: **8.33 ± 0.47 vs 4.00 ± 0.82 Arena** and **5.67 ± 0.94 vs 3.00 ± 0.00 Fresh** with zero forgetting. Incremental nullspace expansion (`expand_nullspace_bases`, `RLVR-v4b`) pushes correctness to **8/12 Arena, 6/8 Fresh, and 11/12 (91.7%) KernelBench L1/L2** at identical MBPP/GSM8K (`81.25% / 84.38%`), while `RLVR-v3` stays the canonical checkpoint per our strict speedup no-regression gate. All numbers are in `competition/submission.yaml` section 3.

## How to reproduce

```bash
python ft-inkling/eval.py --mode both --report_to none
```

1 GPU, measured on Modal H200 without `HF_TOKEN` (`28.88 minutes` for base and final together in `competition/artifacts/frontier/public_notoken_reproduce_h200.log`; also reproduced on RTX 6000 PRO in `competition/logs/valcanon2-reproduce.log`). Downloads public `thinkingmachines/Inkling-2-Mini`, `Episte/inkling2-mini-kernel-nullspace`, and `Episte/inkling2-kernel-eval`.

## What it builds on

Nothing published beyond the base model, openai/gsm8k and google-research-datasets/mbpp eval splits, and the Halo trainer itself.

## Limits

12-step GRPO rounds; kernel suites are 20 synthetic operators plus 12 external KernelBench L1/L2 operators and 8 fused L2/L3 graphs; correct-but-slow outputs occur and count against the fast rate (which is why `RLVR-v3` remains canonical over `RLVR-v4b` despite `RLVR-v4b`'s higher correctness). GSM8K/MBPP probes are 32/16 items. Cross-architecture transfer on `Qwen3-8B` (`enable_thinking=False`, `<think>`-excluded `lora_A`-only basis, 3 seeds in `competition/artifacts/frontier/qwen3_nothink_3seed.json`) beats Tuned `AdamW + KL + Replay` on external KernelBench (`4.67 ± 2.05` vs `2.67 ± 0.94`) and MBPP (`77.1%` vs `70.8%`), while confirming that `lora_B` (`in_features = r`) must not receive a full-rank basis.

## Acknowledgment

- `@Epistetechnician`, 2026-12-02
