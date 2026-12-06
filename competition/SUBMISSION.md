# Submission

## Track

- Track: `ft-inkling`
- Model: `thinkingmachines/Inkling-2-Mini`
- Category (optimization tracks): n/a
- Reference row (optimization tracks): n/a
- Best-use tracks: `modal`, `white-circle`
- Team lead: `@Epistetechnician`
- Branch of the public fork that holds the final code: `work`

## What changed and why

We post-trained Inkling-2-Mini for GPU-kernel synthesis with SFT followed by execution-verified GRPO (RLVR): every rollout is compiled, numerically checked against a PyTorch reference at normal and large magnitude, and benchmarked, so reward is correctness plus measured speedup. The base model truncates all 12 held-out kernel prompts inside circular thinking and scores 0/12; the final model emits concise correct kernels.

The core experiment is a single-variable optimizer ablation. `halo/optimizers/nullspace_echelon.py` implements NullSpaceEchelon: LoRA updates are orthogonalized (polar/Echelon) and projected onto the right-nullspace of a replay basis captured across all three looped passes of Inkling-2-Mini's looped core (240/240 projections bound). The identical pipeline — same data, steps, seed, adapter — with plain AdamW instead collapses: degenerate kernel outputs (0/12 correct) and catastrophic forgetting (MBPP 12.5% vs 50.0% base). NullSpaceEchelon in the same pipeline improves every axis at once. A second arm applies the same method to compositional text-to-SQL continual training (`competition/text_to_sql/`).

## Result

Canonical Modal H200 reproduction (`29.71 min` for base + final together): held-out arena kernels (12, never in training data) go from base 1/12 correct (12/12 truncated, 1.242x) to final **6/12 correct, 6/12 fast >=1.05x** (mean **4.216x**, 0 truncated). Fresh unseen kernels written after training go from 0/8 to **5/8 correct+fast** (mean **4.271x**). External generalization on 12 verbatim `ScalingIntelligence/KernelBench` L1/L2 operators (H200-verified, zero training overlap): base 0/12 -> final **10/12 correct (83.3%), 8/12 fast** (mean **4.256x**). General capability improved rather than regressed: MBPP **56.25% -> 81.25%** (+25.0 pts), GSM8K **81.25% -> 84.38%**. AdamW control (RTX 6000 PRO): 0/12 kernels, MBPP 12.5%. All numbers are in `competition/submission.yaml` section 3.

## How to reproduce

```bash
python ft-inkling/eval.py --mode both --report_to none
```

1 GPU, measured on Modal H200 (29.71 minutes for base and final together; also reproduced on RTX 6000 PRO in `competition/logs/valcanon2-reproduce.log`). Downloads `thinkingmachines/Inkling-2-Mini`, `Episte/inkling2-mini-kernel-nullspace`, and `Episte/inkling2-kernel-eval`.

## What it builds on

Nothing published beyond the base model, openai/gsm8k and google-research-datasets/mbpp eval splits, and the Halo trainer itself.

## Limits

Single seed, single model family, 12-step GRPO rounds. Kernel suites are 20 synthetic operators plus 12 external KernelBench L1/L2 operators; correct-but-slow outputs occur and count against the fast rate. GSM8K/MBPP probes are 32/16 items. The AdamW collapse is observed for this pipeline; other optimizer/LR combinations were not exhaustively searched.

## Acknowledgment

- `@Epistetechnician`, 2026-12-02
