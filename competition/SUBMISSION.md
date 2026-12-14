# Submission

## Track

- Track: `ft-inkling`
- Model: `thinkingmachines/Inkling-2-Mini`
- Best-use tracks: `modal`, `baseten`, `lovable`, `white-circle`
- Writeup: `https://nullspace-kernel-arena.lovable.app`
- X post: `https://x.com/epistetechnic/status/2131833436188864554`
- Team lead: `@Epistetechnician`
- Branch of the public fork that holds the final code: `work`

## What changed and why

This submission post-trains `thinkingmachines/Inkling-2-Mini` with Halo for execution-verified GPU-kernel synthesis. It adds and uses `NullSpaceEchelon` (`halo/optimizers/nullspace_echelon.py`) in a two-stage pipeline: Halo-native LoRA SFT (`examples/sft/inkling2/inkling2-mini-1gpu-lora-kernel-nullspace-echelon.yaml`) followed by execution-verified RL in `ft-inkling/modal_pipeline.py`. The intent is to improve Triton/fused-PyTorch kernel synthesis while constraining updates away from replay activations to reduce catastrophic forgetting.

## Result

Headline reproduce result: **0/12 → 5/12 Arena held-out kernels correct and fast** (speedup at least 1.05x), on one H200. This count was the same in all **3** clean-room repetitions; base and trained models were scored in the same job with the same fixed eval data.

Across the three repetitions, the trained model scored **6/8 correct** on Fresh unseen kernels in every run, with **6/8, 6/8, and 5/8 fast**; base scored **1/8 correct** and **0/8 fast**. The trained model scored **8/12 correct and fast** on the local KernelBench conversion in every run; base scored **0/12**. MBPP moved **9/16 → 13/16** and GSM8K **26/32 → 27/32** in every run. Mean speedups on correct kernels were noisy: Arena **5.5849x, 3.4626x, 4.1191x**; Fresh **3.3713x, 4.0065x, 3.2288x**; KernelBench conversion **4.3458x, 4.7510x, 3.2895x**.

## How to reproduce

```bash
python ft-inkling/eval.py --mode both --report_to none
```

One GPU; measured on Modal H200. The command downloads only public HuggingFace models/data and writes no repository outputs. Measurement evidence is under `competition/artifacts/cleanroom_h200/`.

## What it builds on

Halo, `thinkingmachines/Inkling-2-Mini`, and the public evaluation benchmarks listed in `builds_on` in `competition/submission.yaml`: `ScalingIntelligence/KernelBench` (locally converted L1/L2 subset), `openai/gsm8k` (`main`), `google-research-datasets/mbpp` (`sanitized`), and `openai/openai_humaneval` (extended full-benchmark audit).

## What it does not cover

The trained model still fails **7/12** Arena items, **2/8** Fresh items, and **4/12** local KernelBench-conversion items. In run3, Fresh item `u06` was correct but slower than reference at **0.7382x**. The KernelBench suite is a local conversion of selected L1/L2 tasks, not the official harness verbatim. The general checks are probes of **16** MBPP and **32** GSM8K items, not full official splits. Speedups vary across repetitions because four concurrent grading subprocesses measure CUDA wall-clock; correctness did not change across repetitions. Base `Inkling-2-Mini` truncates at 1,024 tokens on the kernel probes due to thinking loops, and three eval items share operator families with SFT rows (`k03` vs RMSNorm, `u02` vs masked softmax, `u07` `k=3` vs `k=4` router; `u02` and `u07` both scored `0/2`).

## Acknowledgment

- `@Epistetechnician`, 2026-12-02
