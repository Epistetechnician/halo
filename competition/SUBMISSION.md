# Submission

## Track

- Track: `ft-inkling`
- Model: `thinkingmachines/Inkling-2-Mini`
- Category (optimization tracks): n/a
- Reference row (optimization tracks): n/a
- Best-use tracks: none currently claimed
- Team lead: `@Epistetechnician`
- Branch of the public fork that holds the final code: `work`

## What changed and why

We post-trained Inkling-2-Mini for GPU-kernel synthesis with SFT followed by execution-verified GRPO (RLVR): every rollout is compiled, numerically checked against a PyTorch reference at normal and large magnitude, and benchmarked, so reward is correctness plus measured speedup. The base model truncates all 12 held-out kernel prompts inside circular thinking and scores 0/12; the final model emits concise correct kernels.

The core experiment is a single-variable optimizer ablation. `halo/optimizers/nullspace_echelon.py` implements NullSpaceEchelon: LoRA updates are orthogonalized (polar/Echelon) and projected onto the right-nullspace of a replay basis captured across all three looped passes of Inkling-2-Mini's looped core (240/240 projections bound). The identical pipeline — same data, steps, seed, adapter — with plain AdamW instead collapses: degenerate kernel outputs (0/12 correct) and catastrophic forgetting (MBPP 12.5% vs 46.9% base). NullSpaceEchelon in the same pipeline improves every axis at once. A second arm applies the same method to compositional text-to-SQL continual training (`competition/text_to_sql/`).

## Result

Held-out kernel synthesis (12 arena kernels, never in training data): base 0/12 correct -> final 7/12 correct, 6/12 faster than reference (mean 5.53x on correct). Fresh unseen kernels written after training: 6/8 correct+fast (mean 3.60x). General capability did not regress: MBPP 46.9% -> 81.3%, GSM8K 81.2% -> 79.7%. AdamW control: 0/12 kernels, MBPP 12.5%. Numbers are in `competition/submission.yaml` section 3.

## How to reproduce

```bash
python ft-inkling/eval.py --mode both
```

1 GPU, measured on RTX 6000 PRO, about 25 minutes for base and final together. Downloads the public base model, the adapter `Episte/inkling2-mini-kernel-nullspace`, and the eval suites `Episte/inkling2-kernel-eval`; needs no token.

## What it builds on

Nothing published beyond the base model, openai/gsm8k and google-research-datasets/mbpp eval splits, and the Halo trainer itself.

## Limits

Single seed, single model family, 12-step GRPO rounds. Kernel suites are 20 synthetic operators, not production kernels; correct-but-slow outputs occur and count against the fast rate. GSM8K/MBPP probes are 64/32 items. The AdamW collapse is proven for this pipeline; other optimizer/LR combinations were not exhaustively searched.

## Acknowledgment

- `@Epistetechnician`, 2026-12-02
