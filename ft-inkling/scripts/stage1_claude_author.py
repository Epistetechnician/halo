"""Stage 1: Author clean-room Triton primitive attack data via Claude Code CLI + dedup gate.

Generates 48 clean-room training candidates (12 per primitive family):
  1. multidim_stride  — 2D/3D/4D arbitrary stride, reshape, transpose/broadcast reductions
  2. dual_output      — kernels returning 2 tensors (dual tl.store)
  3. odd_boundary     — prime / non-power-of-2 shapes requiring strict mask/boundary indexing
  4. fp32_accum       — high-dynamic-range reductions/activations tested at scale=1.0 & 10.0

Usage:
    python ft-inkling/scripts/stage1_claude_author.py --out ft-inkling/data/round4_candidates.jsonl
"""
# ruff: noqa: PLC0415, T201, SIM115, E741
from __future__ import annotations

import argparse
import concurrent.futures
import json
import re
import subprocess
import sys
from pathlib import Path

FAMILIES = {
    "multidim_stride": {
        "desc": (
            "Multi-dimensional (2D, 3D, or 4D) GPU tensor operations where explicit stride/index arithmetic "
            "and reshaping back to the exact input/output shape are critical (e.g., batched per-head scaling + activation, "
            "3D channel-wise affine + SiLU/Mish, 4D spatial/head mean-centering, 3D broadcasted bias + gating, "
            "2D/3D strided slice/transpose-fused elementwise or row reductions). Do NOT flatten incorrectly."
        ),
        "ops": [
            "3d_channel_affine_mish",
            "4d_head_bias_silu_gate",
            "3d_row_centered_l2_norm",
            "4d_spatial_scale_shift_elu",
            "3d_batched_weighted_sum_lastdim",
            "4d_channel_dropout_free_group_scale",
            "3d_transposed_last2_add_tanh",
            "4d_per_head_rms_scale_relu2",
            "3d_broadcast_row_col_bias_gelu",
            "4d_batched_cosine_proj_norm",
            "3d_strided_even_odd_pair_mix",
            "4d_head_max_subtract_exp_scale",
        ],
    },
    "dual_output": {
        "desc": (
            "Triton kernels that MUST compute and write TWO distinct output tensors in a single fused pass "
            "(dual `tl.store` calls) and return `(out1, out2)` as a Python tuple. Examples: (mean, inv_std), "
            "(normalized_x, rms_stat), (gated_act, pre_act), (row_max, row_lse), (clipped_x, overflow_mask_float), "
            "(centered_x, row_var), (softplus_x, sigmoid_x), (l1_norm, l2_norm) per row."
        ),
        "ops": [
            "dual_row_mean_and_var",
            "dual_row_max_and_logsumexp",
            "dual_rmsnorm_and_inv_rms",
            "dual_layernorm_and_mean",
            "dual_silu_and_sigmoid",
            "dual_softplus_and_tanh",
            "dual_row_l1_and_l2_norms",
            "dual_zscore_and_std",
            "dual_clamp_and_excess",
            "dual_glu_and_gate_prob",
            "dual_min_and_max_per_row",
            "dual_absmax_and_scaled_fp",
        ],
    },
    "odd_boundary": {
        "desc": (
            "Triton kernels operating on NON-POWER-OF-2, odd, and prime tensor dimensions "
            "(e.g., D=333, 509, 777, 1021, 1537, 2051, 3001; rows=137, 521, 1031) where naive BLOCK_SIZE "
            "loads/stores without strict `offs < N` masking cause illegal memory access or garbage padding in reductions. "
            "Always set `other=0.0` (or `-float('inf')` for max) on masked loads."
        ),
        "ops": [
            "odd_prime_row_softmax_777",
            "odd_prime_rmsnorm_1021",
            "odd_prime_layernorm_509",
            "odd_prime_swiglu_1537",
            "odd_prime_row_sum_mean_2051",
            "odd_prime_gelu_bias_333",
            "odd_prime_l2_normalize_1279",
            "odd_prime_log_softmax_641",
            "odd_prime_residual_rmsnorm_883",
            "odd_prime_hardswish_scale_1999",
            "odd_prime_row_var_normalize_419",
            "odd_prime_tanh_gate_add_1103",
        ],
    },
    "fp32_accum": {
        "desc": (
            "High-dynamic-range BF16 kernels that MUST accumulate in FP32 (`tl.float32`) to avoid overflow/drift "
            "at `scale=10.0` (variance, sum-of-squares, exp/softmax, logsumexp, dot products, cosine similarity, "
            "quadratic/cubic activations, scaled norms). Every intermediate accumulation must explicitly cast `.to(tl.float32)` "
            "before reducing and cast back to input dtype only on final `tl.store`."
        ),
        "ops": [
            "fp32_stable_row_logsumexp",
            "fp32_high_scale_layernorm_gelu",
            "fp32_batched_cosine_similarity",
            "fp32_row_variance_scaling",
            "fp32_temperature_softmax_scale",
            "fp32_stable_softplus_residual",
            "fp32_weighted_rms_residual_add",
            "fp32_squared_relu_row_norm",
            "fp32_power_norm_p2_scale",
            "fp32_huber_loss_elementwise_row_mean",
            "fp32_kl_div_from_logits",
            "fp32_sinh_asinh_clamped_norm",
        ],
    },
}


def build_prompt(family: str, op_name: str, desc: str) -> str:
    return f"""Author ONE clean-room, self-contained Triton GPU kernel training example for:
- Primitive family: `{family}`
- Operator id: `r4_{op_name}`
- Family requirements: {desc}

Strict technical constraints:
1. Return ONLY a single valid JSON object (no markdown fences, no commentary) with exact keys:
   `id`, `family`, `signature`, `ref_code`, `inputs_code`, `cand_code`.
2. `id` must be `"r4_{op_name}"` and `family` must be `"{family}"`.
3. `ref_code`: clean PyTorch reference defining `def ref_fn(...):` (same parameter names as `signature`, computing in `.float()` where needed for numerical accuracy, returning bf16 tensor(s)).
4. `inputs_code`: defines `def make_inputs(scale=1.0):` using `torch.manual_seed(...)`, creating CUDA `torch.bfloat16` tensors scaled by `scale`, large enough that a fused Triton kernel is >=1.15x faster than eager PyTorch on an NVIDIA H200 (e.g., 4M-16M elements total; for `odd_boundary` use genuinely odd/prime shapes like (2048, 1021) or (1031, 777)).
5. `cand_code`: complete Python module with `import torch`, `import triton`, `import triton.language as tl`, `@triton.jit` kernel(s), and `def kernel_fn(...):` matching `signature` EXACTLY.
6. Must be numerically accurate within `rtol=2e-2, atol=2e-2` at BOTH `scale=1.0` AND `scale=10.0` (so always accumulate reductions/exps/norms in `tl.float32`, handle `mask` cleanly, handle non-contiguous inputs with `.contiguous()`, and never allocate huge intermediate PyTorch tensors).
7. For `dual_output`, both `ref_fn` and `kernel_fn` MUST return a 2-tuple `(t1, t2)` and the Triton kernel must write both outputs via two `tl.store` calls.
8. Keep `cand_code` concise, idiomatic, and directly runnable on Triton 3.x + PyTorch 2.x CUDA.
"""


def call_claude(family: str, op_name: str, desc: str) -> dict | None:
    prompt = build_prompt(family, op_name, desc)
    try:
        proc = subprocess.run(
            ["claude", "-p", prompt, "--output-format", "text"],
            capture_output=True,
            text=True,
            timeout=120,
        )
        raw = proc.stdout.strip()
        if not raw:
            return None
        # Strip accidental markdown fence if present
        m = re.search(r"\{.*\}", raw, flags=re.DOTALL)
        if not m:
            return None
        obj = json.loads(m.group(0))
        required = {"id", "family", "signature", "ref_code", "inputs_code", "cand_code"}
        if not required.issubset(obj.keys()):
            return None
        obj["id"] = f"r4_{op_name}"
        obj["family"] = family
        obj["scales"] = [1.0, 10.0]
        return obj
    except Exception as e:
        print(f"  [ERR] {op_name}: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
        return None


def _tokens(s: str) -> set[str]:
    return set(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", s.lower()))


def dedup_against_eval(candidates: list[dict]) -> tuple[list[dict], list[dict]]:
    from huggingface_hub import hf_hub_download

    arena = json.load(open(hf_hub_download("Episte/inkling2-kernel-eval", "arena_heldout_12.json", repo_type="dataset")))
    fresh = json.load(open(hf_hub_download("Episte/inkling2-kernel-eval", "fresh_unseen_8.json", repo_type="dataset")))
    eval_items = arena + fresh
    eval_sigs = [(e["id"], _tokens(e["ref_code"])) for e in eval_items]

    kept, dropped = [], []
    for c in candidates:
        ctok = _tokens(c["ref_code"])
        max_j, max_id = 0.0, ""
        for eid, etok in eval_sigs:
            if not ctok or not etok:
                continue
            j = len(ctok & etok) / len(ctok | etok)
            if j > max_j:
                max_j, max_id = j, eid
        if max_j > 0.65:
            dropped.append({"id": c["id"], "max_jaccard": round(max_j, 3), "matched_eval": max_id})
        else:
            c["max_eval_jaccard"] = round(max_j, 3)
            kept.append(c)
    return kept, dropped


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="ft-inkling/data/round4_candidates.jsonl")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--per-family", type=int, default=12)
    args = ap.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    jobs = []
    for fam, cfg in FAMILIES.items():
        for op in cfg["ops"][: args.per_family]:
            jobs.append((fam, op, cfg["desc"]))

    print(f"Authoring {len(jobs)} clean-room candidates via Claude Code CLI (workers={args.workers})...", flush=True)
    raw_cands = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(call_claude, fam, op, desc): (fam, op) for fam, op, desc in jobs}
        for fut in concurrent.futures.as_completed(futs):
            fam, op = futs[fut]
            res = fut.result()
            if res is not None:
                raw_cands.append(res)
                print(f"  [OK  {len(raw_cands):02d}/{len(jobs):02d}] {fam:16s} r4_{op}", flush=True)
            else:
                print(f"  [MISS] {fam:16s} r4_{op}", flush=True)

    kept, dropped = dedup_against_eval(raw_cands)
    print(f"\nDedup gate vs 20 eval kernels: kept={len(kept)}, dropped={len(dropped)}", flush=True)
    if dropped:
        print("Dropped near-duplicates:", json.dumps(dropped, indent=2), flush=True)

    with out_path.open("w") as f:
        for row in kept:
            f.write(json.dumps(row) + "\n")
    print(f"Wrote {len(kept)} candidates to {out_path}", flush=True)


if __name__ == "__main__":
    main()
