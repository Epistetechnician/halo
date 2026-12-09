# ruff: noqa: PLC0415, T201, SIM115
"""Head-to-head H200 KernelBench eval of Qwen/Qwen4-35B-A3B-FP8 (off + high) vs 4B Inkling-2-Mini.

Evaluates Qwen/Qwen4-35B-A3B-FP8 on the EXACT same 3 verbatim H200 suites used for
Episte/inkling2-mini-kernel-nullspace:
  1. KB-38 L1: 38 stateless verbatim ScalingIntelligence/KernelBench level_1 ops
  2. KB-12 L1/L2: 12 verbatim KernelBench L1/L2 ops (ft-inkling/data/kernelbench_eval_12.json)
  3. KB-8 L2/L3: 8 fused multi-op graphs (KERNELBENCH_L2L3_8 from ft-inkling/modal_frontier.py)

Runs two modes:
  - off:  reasoning_effort="off",  max_tokens=1024, temperature=0.0  (exact apples-to-apples greedy)
  - high: reasoning_effort="high", max_tokens=4096, temperature=1.0, top_p=0.95 (Qwen4 recommended)

Terminates vLLM before grading so every kernel is compiled, verified, and timed on an IDLE H200.

Usage:
  MODAL_PROFILE=chromocadaceus modal run ft-inkling/modal_qwen4_kb_eval.py
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import modal

REPO_ROOT = Path(__file__).resolve().parents[1]
MODEL_ID = "Qwen/Qwen4-35B-A3B-FP8"

app = modal.App("halo-qwen4-kb-h200")
hf_vol = modal.Volume.from_name("halo-hf-cache", create_if_missing=True)

image = (
    modal.Image.from_registry("vllm/vllm-openai:qwen4", add_python=None)
    .entrypoint([])
    .run_commands(
        'PY=$(command -v python3 || ls /opt/*/bin/python3 /usr/local/bin/python3 /usr/bin/python3 2>/dev/null | head -n1); '
        'echo "Using python: $PY"; '
        'ln -sf "$PY" /usr/local/bin/python; '
        'if command -v uv >/dev/null 2>&1; then uv pip install --python "$PY" datasets openai; '
        'else "$PY" -m pip install datasets openai; fi'
    )
    .env(
        {
            "HF_HOME": "/vol/hf",
            "HF_HUB_CACHE": "/vol/hf/hub",
            "TRITON_CACHE_DIR": "/tmp/triton_cache",
            "TOKENIZERS_PARALLELISM": "false",
            "VLLM_USE_RUST_FRONTEND": "1",
        }
    )
    .add_local_file(
        str(REPO_ROOT / "ft-inkling/data/kernelbench_eval_12.json"),
        "/root/kernelbench_eval_12.json",
    )
)

SYSTEM_PROMPT = (
    "You are a Triton GPU kernel engineer. Write a complete, self-contained Python module "
    "implementing the requested PyTorch operator as a fused Triton kernel. "
    "Output ONLY a single ```python ... ``` code block defining the required entry function "
    "(and any @triton.jit helper kernels). Use float32 accumulators for reductions/norms/exp, "
    "handle arbitrary non-power-of-2 shapes with proper masks, and do not include markdown prose."
)

KERNELBENCH_L2L3_8 = [
    {
        "id": "kbl2_01_linear_gelu_scale",
        "level": "L2",
        "prompt": (
            "Write a Triton GPU kernel module defining `fused_linear_gelu_scale(x, weight, bias, scale)` "
            "computing `torch.nn.functional.gelu(torch.nn.functional.linear(x, weight, bias), approximate='tanh') * scale` "
            "for 2D float16/bfloat16 tensors `x: [M, K]`, `weight: [N, K]`, `bias: [N]`."
        ),
        "entry": "fused_linear_gelu_scale",
        "ref_code": (
            "import torch\nimport torch.nn.functional as F\n"
            "def ref_fn(x, weight, bias, scale):\n"
            "    return F.gelu(F.linear(x, weight, bias), approximate='tanh') * scale\n"
            "def make_inputs(scale=1.0):\n"
            "    torch.manual_seed(42)\n"
            "    x = torch.randn(256, 512, device='cuda', dtype=torch.bfloat16) * scale\n"
            "    w = torch.randn(512, 512, device='cuda', dtype=torch.bfloat16) * 0.05\n"
            "    b = torch.randn(512, device='cuda', dtype=torch.bfloat16) * 0.1\n"
            "    return (x, w, b, 0.5)\n"
        ),
    },
    {
        "id": "kbl2_02_rmsnorm_residual_mul",
        "level": "L2",
        "prompt": (
            "Write a Triton GPU kernel module defining `fused_rmsnorm_residual_mul(x, res, weight, gate, eps=1e-6)` "
            "computing `h = x + res; norm = h * torch.rsqrt(h.float().pow(2).mean(-1, keepdim=True) + eps).to(h.dtype) * weight; return norm * torch.sigmoid(gate)` "
            "for 2D tensors `[M, D]` and `weight: [D]`."
        ),
        "entry": "fused_rmsnorm_residual_mul",
        "ref_code": (
            "import torch\n"
            "def ref_fn(x, res, weight, gate, eps=1e-6):\n"
            "    h = x + res\n"
            "    inv = torch.rsqrt(h.float().pow(2).mean(dim=-1, keepdim=True) + eps)\n"
            "    return (h.float() * inv).to(h.dtype) * weight * torch.sigmoid(gate)\n"
            "def make_inputs(scale=1.0):\n"
            "    torch.manual_seed(43)\n"
            "    x = torch.randn(512, 1024, device='cuda', dtype=torch.bfloat16) * scale\n"
            "    res = torch.randn(512, 1024, device='cuda', dtype=torch.bfloat16) * scale\n"
            "    w = torch.randn(1024, device='cuda', dtype=torch.bfloat16) + 1.0\n"
            "    g = torch.randn(512, 1024, device='cuda', dtype=torch.bfloat16)\n"
            "    return (x, res, w, g, 1e-6)\n"
        ),
    },
    {
        "id": "kbl2_03_swiglu_bias_add",
        "level": "L2",
        "prompt": (
            "Write a Triton GPU kernel module defining `fused_swiglu_bias_add(gate, up, bias_g, bias_u, residual)` "
            "computing `torch.nn.functional.silu(gate + bias_g) * (up + bias_u) + residual` "
            "for 2D tensors `[M, D]` and 1D biases `[D]`."
        ),
        "entry": "fused_swiglu_bias_add",
        "ref_code": (
            "import torch\nimport torch.nn.functional as F\n"
            "def ref_fn(gate, up, bias_g, bias_u, residual):\n"
            "    return F.silu(gate + bias_g) * (up + bias_u) + residual\n"
            "def make_inputs(scale=1.0):\n"
            "    torch.manual_seed(44)\n"
            "    g = torch.randn(512, 2048, device='cuda', dtype=torch.bfloat16) * scale\n"
            "    u = torch.randn(512, 2048, device='cuda', dtype=torch.bfloat16) * scale\n"
            "    bg = torch.randn(2048, device='cuda', dtype=torch.bfloat16) * 0.1\n"
            "    bu = torch.randn(2048, device='cuda', dtype=torch.bfloat16) * 0.1\n"
            "    r = torch.randn(512, 2048, device='cuda', dtype=torch.bfloat16) * scale\n"
            "    return (g, u, bg, bu, r)\n"
        ),
    },
    {
        "id": "kbl2_04_layernorm_affine_gelu",
        "level": "L2",
        "prompt": (
            "Write a Triton GPU kernel module defining `fused_layernorm_gelu(x, weight, bias, eps=1e-5)` "
            "computing LayerNorm over the last dim followed by tanh-approximate GELU for 2D tensor `[M, D]`."
        ),
        "entry": "fused_layernorm_gelu",
        "ref_code": (
            "import torch\nimport torch.nn.functional as F\n"
            "def ref_fn(x, weight, bias, eps=1e-5):\n"
            "    y = F.layer_norm(x.float(), (x.shape[-1],), weight.float(), bias.float(), eps).to(x.dtype)\n"
            "    return F.gelu(y, approximate='tanh')\n"
            "def make_inputs(scale=1.0):\n"
            "    torch.manual_seed(45)\n"
            "    x = torch.randn(512, 1024, device='cuda', dtype=torch.bfloat16) * scale\n"
            "    w = torch.randn(1024, device='cuda', dtype=torch.bfloat16) + 1.0\n"
            "    b = torch.randn(1024, device='cuda', dtype=torch.bfloat16) * 0.1\n"
            "    return (x, w, b, 1e-5)\n"
        ),
    },
    {
        "id": "kbl2_05_masked_softmax_scale",
        "level": "L2",
        "prompt": (
            "Write a Triton GPU kernel module defining `fused_masked_softmax_scale(scores, mask, scale)` "
            "computing `torch.softmax(scores.float() * scale + mask.float(), dim=-1).to(scores.dtype)` "
            "for 2D tensors `[M, N]`."
        ),
        "entry": "fused_masked_softmax_scale",
        "ref_code": (
            "import torch\n"
            "def ref_fn(scores, mask, scale):\n"
            "    return torch.softmax(scores.float() * scale + mask.float(), dim=-1).to(scores.dtype)\n"
            "def make_inputs(scale=1.0):\n"
            "    torch.manual_seed(46)\n"
            "    s = torch.randn(512, 1024, device='cuda', dtype=torch.bfloat16) * scale\n"
            "    m = torch.where(torch.rand(512, 1024, device='cuda') > 0.2, 0.0, -1e4).to(torch.bfloat16)\n"
            "    return (s, m, 0.125)\n"
        ),
    },
    {
        "id": "kbl2_06_logsumexp_sub_softmax",
        "level": "L2",
        "prompt": (
            "Write a Triton GPU kernel module defining `fused_log_softmax_kl(logits, targets)` "
            "computing per-row cross-entropy loss `-(targets.float() * torch.log_softmax(logits.float(), dim=-1)).sum(dim=-1)` "
            "returning a 1D float32 tensor `[M]` for 2D inputs `[M, V]`."
        ),
        "entry": "fused_log_softmax_kl",
        "ref_code": (
            "import torch\n"
            "def ref_fn(logits, targets):\n"
            "    lsm = torch.log_softmax(logits.float(), dim=-1)\n"
            "    return -(targets.float() * lsm).sum(dim=-1)\n"
            "def make_inputs(scale=1.0):\n"
            "    torch.manual_seed(47)\n"
            "    logits = torch.randn(256, 1024, device='cuda', dtype=torch.bfloat16) * scale\n"
            "    targets = torch.softmax(torch.randn(256, 1024, device='cuda', dtype=torch.float32), dim=-1).to(torch.bfloat16)\n"
            "    return (logits, targets)\n"
        ),
    },
    {
        "id": "kbl3_07_fused_attention_scores_v",
        "level": "L3",
        "prompt": (
            "Write a Triton GPU kernel module defining `fused_sdpa_2d(q, k, v, scale)` "
            "computing scaled dot-product attention `torch.softmax((q.float() @ k.float().T) * scale, dim=-1) @ v.float()` "
            "cast back to `q.dtype` for 2D tensors `q: [S, D]`, `k: [S, D]`, `v: [S, D]`."
        ),
        "entry": "fused_sdpa_2d",
        "ref_code": (
            "import torch\n"
            "def ref_fn(q, k, v, scale):\n"
            "    att = torch.softmax((q.float() @ k.float().T) * scale, dim=-1)\n"
            "    return (att @ v.float()).to(q.dtype)\n"
            "def make_inputs(scale=1.0):\n"
            "    torch.manual_seed(48)\n"
            "    q = torch.randn(256, 64, device='cuda', dtype=torch.bfloat16) * (0.5 * scale)\n"
            "    k = torch.randn(256, 64, device='cuda', dtype=torch.bfloat16) * (0.5 * scale)\n"
            "    v = torch.randn(256, 64, device='cuda', dtype=torch.bfloat16) * scale\n"
            "    return (q, k, v, 0.125)\n"
        ),
    },
    {
        "id": "kbl3_08_fused_mlp_residual_norm",
        "level": "L3",
        "prompt": (
            "Write a Triton GPU kernel module defining `fused_norm_add_silu_mul(x, res, w_norm, gate, eps=1e-6)` "
            "computing `y = x + res`, RMSNorm over last dim with `w_norm`, and returning `torch.nn.functional.silu(y_norm) * gate` "
            "for 2D `[M, D]` tensors."
        ),
        "entry": "fused_norm_add_silu_mul",
        "ref_code": (
            "import torch\nimport torch.nn.functional as F\n"
            "def ref_fn(x, res, w_norm, gate, eps=1e-6):\n"
            "    h = x + res\n"
            "    inv = torch.rsqrt(h.float().pow(2).mean(dim=-1, keepdim=True) + eps)\n"
            "    yn = (h.float() * inv).to(h.dtype) * w_norm\n"
            "    return F.silu(yn) * gate\n"
            "def make_inputs(scale=1.0):\n"
            "    torch.manual_seed(49)\n"
            "    x = torch.randn(512, 1024, device='cuda', dtype=torch.bfloat16) * scale\n"
            "    r = torch.randn(512, 1024, device='cuda', dtype=torch.bfloat16) * scale\n"
            "    w = torch.randn(1024, device='cuda', dtype=torch.bfloat16) + 1.0\n"
            "    g = torch.randn(512, 1024, device='cuda', dtype=torch.bfloat16)\n"
            "    return (x, r, w, g, 1e-6)\n"
        ),
    },
]


def _extract_python_block(text: str, require_symbol: str | None = None) -> str:
    blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", text, flags=re.DOTALL)
    if blocks:
        if require_symbol:
            for blk in reversed(blocks):
                if require_symbol in blk:
                    return blk.strip()
        return blocks[-1].strip()
    return text.strip()


def _run_py_check(code: str, timeout: int = 15) -> tuple[bool, str]:
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
        tf.write(code)
        path = tf.name
    try:
        p = subprocess.run([sys.executable, path], capture_output=True, text=True, timeout=timeout)
        return (p.returncode == 0), (p.stderr or p.stdout)[-180:]
    except subprocess.TimeoutExpired:
        return False, "TimeoutExpired"
    finally:
        with contextlib.suppress(OSError):
            os.unlink(path)


def _select_kb38_l1() -> list[dict[str, Any]]:
    from datasets import load_dataset

    selected: list[dict[str, Any]] = []
    ds = load_dataset("ScalingIntelligence/KernelBench", split="level_1")
    for row in ds:
        if len(selected) >= 40:
            break
        code = row["code"]
        if "get_init_inputs():\n    return []" not in code and "get_init_inputs():\n    return [ ]" not in code:
            continue
        probe = (
            "import torch\n"
            f"{code}\n"
            "def _to_cuda(o):\n"
            "    return o.cuda() if isinstance(o, torch.Tensor) else type(o)(_to_cuda(x) for x in o) if isinstance(o, (list, tuple)) else o\n"
            "m = Model(*get_init_inputs()).cuda().eval()\n"
            "args = _to_cuda(get_inputs())\n"
            "with torch.no_grad():\n"
            "    out = m(*args)\n"
            "assert isinstance(out, torch.Tensor) and out.dtype.is_floating_point\n"
        )
        ok, _ = _run_py_check(probe, timeout=15)
        if not ok:
            continue
        selected.append(
            {
                "id": f"level_1_{row['problem_id']}_{row['name']}",
                "level": "level_1",
                "problem_id": int(row["problem_id"]),
                "name": row["name"],
                "code": code,
            }
        )
    return selected


def _grade_kb38_item(kb_code: str, cand_code: str) -> dict[str, Any]:
    harness = f"""
import json, statistics, time, torch, torch.nn as nn, torch.nn.functional as F
try:
    import triton, triton.language as tl
except Exception:
    pass
{kb_code}
def _to_cuda(obj):
    if isinstance(obj, torch.Tensor): return obj.cuda()
    if isinstance(obj, (list, tuple)): return type(obj)(_to_cuda(x) for x in obj)
    return obj
torch.manual_seed(0)
_ref_model = Model(*get_init_inputs()).cuda().eval()
def ref_fn(*args):
    with torch.no_grad(): return _ref_model(*args)
{cand_code}
def _time(fn, args, warmup=5, runs=20):
    for _ in range(warmup): fn(*args)
    torch.cuda.synchronize()
    ts = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn(*args)
        torch.cuda.synchronize()
        ts.append((time.perf_counter() - t0) * 1000.0)
    return statistics.median(ts)
try:
    assert "kernel_fn" in globals(), "kernel_fn not defined"
    torch.manual_seed(42)
    args = _to_cuda(get_inputs())
    ref = ref_fn(*args)
    out = kernel_fn(*args)
    assert isinstance(ref, torch.Tensor) and isinstance(out, torch.Tensor), "tensor output required"
    assert out.shape == ref.shape, f"shape {{out.shape}} != {{ref.shape}}"
    max_err = float((out.float() - ref.float()).abs().max().item())
    assert torch.allclose(out.float(), ref.float(), rtol=2e-2, atol=2e-2), f"max_err={{max_err:.5f}}"
    ref_ms = _time(ref_fn, args)
    cand_ms = _time(kernel_fn, args)
    speedup = ref_ms / max(cand_ms, 1e-9)
    print("RESULT_JSON:" + json.dumps({{
        "compiled": True, "correct": True, "max_err": round(max_err, 6),
        "ref_ms": round(ref_ms, 4), "cand_ms": round(cand_ms, 4),
        "speedup": round(speedup, 4), "uses_triton": "@triton.jit" in {cand_code!r},
    }}))
except Exception as e:
    print("RESULT_JSON:" + json.dumps({{
        "compiled": not isinstance(e, SyntaxError), "correct": False,
        "error": f"{{type(e).__name__}}: {{str(e)[:220]}}",
    }}))
"""
    return _exec_grade_harness(harness)


def _grade_ref_inputs_item(ref_code: str, entry: str, cand_code: str, scales: list[float]) -> dict[str, Any]:
    harness = f"""
import json, statistics, time, torch, torch.nn as nn, torch.nn.functional as F
try:
    import triton, triton.language as tl
except Exception:
    pass
{ref_code}
{cand_code}
def _time(fn, args, warmup=5, runs=20):
    for _ in range(warmup): fn(*args)
    torch.cuda.synchronize()
    ts = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn(*args)
        torch.cuda.synchronize()
        ts.append((time.perf_counter() - t0) * 1000.0)
    return statistics.median(ts)
try:
    assert "{entry}" in globals(), "{entry} not defined"
    fn = globals()["{entry}"]
    max_err_all = 0.0
    for sc in {scales!r}:
        args = make_inputs(scale=sc)
        ref = ref_fn(*args)
        out = fn(*args)
        assert isinstance(ref, torch.Tensor) and isinstance(out, torch.Tensor), "tensor output required"
        assert out.shape == ref.shape, f"shape {{out.shape}} != {{ref.shape}}"
        err = float((out.float() - ref.float()).abs().max().item())
        max_err_all = max(max_err_all, err)
        assert torch.allclose(out.float(), ref.float(), rtol=2e-2, atol=2e-2), f"scale={{sc}} max_err={{err:.5f}}"
    args = make_inputs(scale=1.0)
    ref_ms = _time(ref_fn, args)
    cand_ms = _time(fn, args)
    speedup = ref_ms / max(cand_ms, 1e-9)
    print("RESULT_JSON:" + json.dumps({{
        "compiled": True, "correct": True, "max_err": round(max_err_all, 6),
        "ref_ms": round(ref_ms, 4), "cand_ms": round(cand_ms, 4),
        "speedup": round(speedup, 4), "uses_triton": "@triton.jit" in {cand_code!r},
    }}))
except Exception as e:
    print("RESULT_JSON:" + json.dumps({{
        "compiled": not isinstance(e, SyntaxError), "correct": False,
        "error": f"{{type(e).__name__}}: {{str(e)[:220]}}",
    }}))
"""
    return _exec_grade_harness(harness)


def _exec_grade_harness(harness: str) -> dict[str, Any]:
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
        tf.write(harness)
        path = tf.name
    try:
        p = subprocess.run([sys.executable, path], capture_output=True, text=True, timeout=60)
        for line in reversed(p.stdout.splitlines()):
            if line.startswith("RESULT_JSON:"):
                return json.loads(line[len("RESULT_JSON:") :])
        return {"compiled": False, "correct": False, "error": (p.stderr or p.stdout)[-220:]}
    except subprocess.TimeoutExpired:
        return {"compiled": True, "correct": False, "error": "TimeoutExpired"}
    finally:
        with contextlib.suppress(OSError):
            os.unlink(path)


def _summarize(details: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(details)
    corr = [r for r in details if r.get("correct")]
    fast105 = [r for r in corr if r.get("speedup", 0.0) >= 1.05]
    fast20 = [r for r in corr if r.get("speedup", 0.0) >= 2.0]
    triton_ok = [r for r in corr if r.get("uses_triton")]
    mean_sp = sum(r["speedup"] for r in corr) / len(corr) if corr else 0.0
    max_sp = max((r["speedup"] for r in corr), default=0.0)
    mean_tok = sum(r.get("completion_tokens", 0) for r in details) / max(n, 1)
    return {
        "total": n,
        "correct": len(corr),
        "correct_pct": round(100.0 * len(corr) / max(n, 1), 2),
        "fast_1_05x": len(fast105),
        "fast_2_0x": len(fast20),
        "triton_correct": len(triton_ok),
        "mean_speedup_correct": round(mean_sp, 4),
        "max_speedup": round(max_sp, 4),
        "mean_completion_tokens": round(mean_tok, 1),
    }


@app.function(image=image, gpu="H200", timeout=3600, volumes={"/vol": hf_vol})
def run_qwen4_kb_eval(mode_list: list[str] | None = None, high_max_tokens: int = 16384) -> dict[str, Any]:
    import torch
    from openai import OpenAI

    t0 = time.time()
    gpu_name = torch.cuda.get_device_name(0)
    active_modes = mode_list or ["off", "high"]
    print(f"=== Qwen4-35B-A3B-FP8 H200 KernelBench Eval ({gpu_name}) modes={active_modes} high_max_tok={high_max_tokens} ===", flush=True)

    # 1. Load all 3 verbatim suites BEFORE starting vLLM
    kb38 = _select_kb38_l1()
    kb12 = json.loads(Path("/root/kernelbench_eval_12.json").read_text())
    kb8 = KERNELBENCH_L2L3_8
    print(f"Loaded suites: KB38_L1={len(kb38)}, KB12_L1L2={len(kb12)}, KB8_L2L3={len(kb8)}", flush=True)

    # Build unified prompt list matching our exact Inkling-2-Mini prompts
    tasks: list[dict[str, Any]] = []
    for op in kb38:
        tasks.append(
            {
                "suite": "kb38_l1",
                "id": op["id"],
                "entry": "kernel_fn",
                "messages": [
                    {
                        "role": "user",
                        "content": (
                            "Write a faster GPU implementation of the reference PyTorch `Model.forward` below for NVIDIA GPU "
                            "(Triton `@triton.jit` kernel or fused PyTorch).\n"
                            "Your function MUST be named `kernel_fn` taking the exact same tensor arguments as `Model.forward` (excluding `self`) "
                            "and match `Model().cuda()(*get_inputs())` numerically within `2e-2`.\n"
                            "Return ONLY a single ```python ... ``` code block containing all necessary imports and `kernel_fn`.\n\n"
                            f"Reference (`{op['name']}`):\n```python\n{op['code'].strip()}\n```"
                        ),
                    }
                ],
                "item": op,
            }
        )
    for item in kb12:
        tasks.append(
            {
                "suite": "kb12_l1l2",
                "id": item["id"],
                "entry": "kernel_fn",
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": (
                            f"Implement `{item['signature']}` as a fast Triton GPU kernel matching the PyTorch reference:\n\n"
                            f"```python\n{item['ref_code'].strip()}\n{item['inputs_code'].strip()}\n```"
                        ),
                    },
                ],
                "item": item,
            }
        )
    for item in kb8:
        tasks.append(
            {
                "suite": "kb8_l2l3",
                "id": item["id"],
                "entry": item["entry"],
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": item["prompt"]},
                ],
                "item": item,
            }
        )

    # 2. Launch vLLM server for Qwen/Qwen4-35B-A3B-FP8
    vllm_log = open("/tmp/vllm_qwen4.log", "w")
    cmd = [
        "vllm",
        "serve",
        MODEL_ID,
        "--trust-remote-code",
        "--language-model-only",
        "--enable-prefix-caching",
        "--tensor-parallel-size",
        "1",
        "--max-model-len",
        "24576",
        "--disable-flashinfer-autotune",
        "--reasoning-parser",
        "qwen4",
        "--host",
        "127.0.0.1",
        "--port",
        "8000",
    ]
    print("Starting vLLM server:", " ".join(cmd), flush=True)
    proc = subprocess.Popen(cmd, stdout=vllm_log, stderr=subprocess.STDOUT)

    ready = False
    for wait_i in range(450):  # up to 15 min for first download + load
        if proc.poll() is not None:
            vllm_log.close()
            tail = Path("/tmp/vllm_qwen4.log").read_text()[-2500:]
            raise RuntimeError(f"vLLM exited early (rc={proc.returncode}):\n{tail}")
        try:
            with urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=2) as r:
                if r.status == 200:
                    ready = True
                    break
        except OSError as exc:
            if wait_i % 30 == 0:
                print(f"  health check pending: {exc}", flush=True)
        if wait_i % 15 == 0:
            print(f"  waiting for vLLM health... ({wait_i * 2}s)", flush=True)
        time.sleep(2)
    if not ready:
        proc.terminate()
        vllm_log.close()
        tail = Path("/tmp/vllm_qwen4.log").read_text()[-2500:]
        raise RuntimeError(f"vLLM health timed out:\n{tail}")
    print(f"vLLM ready in {time.time() - t0:.1f}s!", flush=True)

    client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="EMPTY")

    all_modes = {
        "off": {
            "reasoning_effort": "off",
            "max_tokens": 1024,
            "temperature": 0.0,
        },
        "high": {
            "reasoning_effort": "high",
            "max_tokens": high_max_tokens,
            "temperature": 1.0,
            "top_p": 0.95,
        },
    }
    modes = {k: all_modes[k] for k in active_modes}

    raw_gens: dict[str, list[dict[str, Any]]] = {}
    try:
        for mode_name, cfg in modes.items():
            tm = time.time()
            print(f"\n--- Generating {len(tasks)} kernels for mode={mode_name} ---", flush=True)

            def _gen_one(task: dict[str, Any], cfg: dict[str, Any] = cfg) -> dict[str, Any]:
                kwargs: dict[str, Any] = {
                    "model": MODEL_ID,
                    "messages": task["messages"],
                    "max_tokens": cfg["max_tokens"],
                    "temperature": cfg["temperature"],
                    "extra_body": {
                        "chat_template_kwargs": {
                            "reasoning_effort": cfg["reasoning_effort"],
                        }
                    },
                }
                if "top_p" in cfg:
                    kwargs["top_p"] = cfg["top_p"]
                try:
                    resp = client.chat.completions.create(**kwargs)
                    msg = resp.choices[0].message
                    content = msg.content or ""
                    reasoning = getattr(msg, "reasoning_content", None) or ""
                    comp_tok = int(resp.usage.completion_tokens) if resp.usage else 0
                    return {
                        "suite": task["suite"],
                        "id": task["id"],
                        "entry": task["entry"],
                        "content": content,
                        "reasoning_len": len(reasoning),
                        "completion_tokens": comp_tok,
                        "finish_reason": resp.choices[0].finish_reason,
                    }
                except Exception as exc:
                    return {
                        "suite": task["suite"],
                        "id": task["id"],
                        "entry": task["entry"],
                        "content": "",
                        "reasoning_len": 0,
                        "completion_tokens": 0,
                        "error": f"{type(exc).__name__}: {str(exc)[:200]}",
                    }

            with ThreadPoolExecutor(max_workers=16) as ex:
                outs = list(ex.map(_gen_one, tasks))
            raw_gens[mode_name] = outs
            print(
                f"Mode={mode_name} generated {len(outs)} responses in {time.time() - tm:.1f}s "
                f"(mean_tok={sum(o['completion_tokens'] for o in outs) / len(outs):.1f})",
                flush=True,
            )
    finally:
        # 3. Stop vLLM cleanly so H200 is 100% idle for kernel verification & timing
        print("\nStopping vLLM server to free H200 for idle-GPU verification...", flush=True)
        proc.terminate()
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        vllm_log.close()
        time.sleep(3)
        torch.cuda.empty_cache()

    # Persist raw generations on volume
    out_dir = Path("/vol/runs/qwen4_kb")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "generations.json").write_text(json.dumps(raw_gens, indent=2))
    hf_vol.commit()

    # 4. Verify & benchmark every kernel sequentially on idle H200
    task_map = {(t["suite"], t["id"]): t for t in tasks}
    results: dict[str, Any] = {
        "gpu": gpu_name,
        "model": MODEL_ID,
        "suites": {"kb38_l1": len(kb38), "kb12_l1l2": len(kb12), "kb8_l2l3": len(kb8)},
        "inkling2_mini_reference": {
            "kb38_l1": {"correct": 33, "total": 38, "fast_1_05x": 11},
            "kb12_l1l2_v3": {"correct": 10, "total": 12, "fast_1_05x": 8, "mean_speedup": 4.256},
            "kb12_l1l2_v4b": {"correct": 11, "total": 12},
            "kb8_l2l3": {"correct": 3, "total": 8},
        },
        "modes": {},
    }

    for mode_name, outs in raw_gens.items():
        print(f"\n=== Verifying mode={mode_name} on IDLE {gpu_name} ===", flush=True)
        by_suite: dict[str, list[dict[str, Any]]] = {"kb38_l1": [], "kb12_l1l2": [], "kb8_l2l3": []}
        for o in outs:
            t = task_map[(o["suite"], o["id"])]
            cand = _extract_python_block(o["content"], require_symbol=f"def {o['entry']}")
            if o["suite"] == "kb38_l1":
                res = _grade_kb38_item(t["item"]["code"], cand)
            elif o["suite"] == "kb12_l1l2":
                ref_full = t["item"]["ref_code"] + "\n" + t["item"]["inputs_code"]
                res = _grade_ref_inputs_item(ref_full, "kernel_fn", cand, t["item"].get("private_scales", [1.0, 10.0]))
            else:
                res = _grade_ref_inputs_item(t["item"]["ref_code"], t["entry"], cand, [1.0, 10.0])
            res["id"] = o["id"]
            res["completion_tokens"] = o["completion_tokens"]
            res["finish_reason"] = o.get("finish_reason")
            by_suite[o["suite"]].append(res)
            status = f"{res.get('speedup', 0):.2f}x" if res.get("correct") else res.get("error", "fail")[:60]
            print(f"  [{mode_name}/{o['suite']}] {o['id'][:36]:36s} ok={str(res.get('correct')):5s} {status}", flush=True)

        mode_summary = {s: _summarize(d) for s, d in by_suite.items()}
        print(f"\nSUMMARY [{mode_name}]: {json.dumps(mode_summary)}", flush=True)
        results["modes"][mode_name] = {
            "summary": mode_summary,
            "details": by_suite,
        }

    results["wall_s"] = round(time.time() - t0, 1)
    (out_dir / "qwen4_35b_a3b_kb_h200.json").write_text(json.dumps(results, indent=2))
    hf_vol.commit()
    return results


@app.local_entrypoint()
def main(modes: str = "off,high", high_max_tokens: int = 16384):
    mode_list = [m.strip() for m in modes.split(",") if m.strip()]
    res = run_qwen4_kb_eval.remote(mode_list=mode_list, high_max_tokens=high_max_tokens)
    out_path = REPO_ROOT / "competition/artifacts/full_bench/qwen4_35b_a3b_kb_h200.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists() and len(mode_list) == 1:
        existing = json.loads(out_path.read_text())
        for k, v in res["modes"].items():
            key = f"{k}_{high_max_tokens}" if k == "high" else k
            existing["modes"][key] = v
        existing[f"wall_s_{mode_list[0]}"] = res["wall_s"]
        out_path.write_text(json.dumps(existing, indent=2))
    else:
        out_path.write_text(json.dumps(res, indent=2))
    print(f"\nSaved artifact: {out_path}")
    for mode_name, mdata in res["modes"].items():
        print(f"\n=== {MODEL_ID} ({mode_name}, max_tok={high_max_tokens if mode_name == 'high' else 1024}) ===")
        for sname, s in mdata["summary"].items():
            print(
                f"  {sname:10s}: {s['correct']:2d}/{s['total']:2d} ({s['correct_pct']:5.1f}%) "
                f"fast>=1.05x={s['fast_1_05x']:2d} triton={s['triton_correct']:2d} "
                f"mean_sp={s['mean_speedup_correct']:.3f}x max_sp={s['max_speedup']:.2f}x "
                f"mean_tok={s['mean_completion_tokens']}"
            )
