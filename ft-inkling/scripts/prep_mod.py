# ruff: noqa
"""Phase #2 Prep on Modal H200:
1. Fair 4,096-token base Inkling-2-Mini check on the 12 held-out eval kernels.
2. Generate, H200-execute, numerically verify (normal + large-mag), and benchmark
   a zero-overlap training corpus of Triton & fused-PyTorch GPU kernel optimizations.
3. Mix in 20% train-split GSM8K/MBPP replay (zero test overlap) and export Halo SFT JSONL.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import modal

APP_NAME = "halo-phase2-prep-verify"
MODEL_ID = "thinkingmachines/Inkling-2-Mini"
HALO_IMAGE = "public.ecr.aws/whitecircle/halo:hopper"

app = modal.App(APP_NAME)
hf_vol = modal.Volume.from_name("halo-hf-cache", create_if_missing=True)

image = modal.Image.from_registry(HALO_IMAGE).env(
    {
        "HF_HOME": "/vol/hf",
        "HF_DATASETS_CACHE": "/vol/hf/datasets",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "TOKENIZERS_PARALLELISM": "false",
    }
)

# 12 held-out eval challenges (STRICTLY HELD OUT — never in train)
EVAL_CHALLENGES = [
    {
        "id": "k01_softcapped_swiglu",
        "signature": "def kernel_fn(x, w_gate, w_up):",
        "ref_code": """
import torch, torch.nn.functional as F
SOFTCAP = 30.0
def ref_fn(x, w_gate, w_up):
    gate = SOFTCAP * torch.tanh(F.linear(x, w_gate) / SOFTCAP)
    up = F.linear(x, w_up)
    return F.silu(gate) * up
""",
        "inputs_code": """
def make_inputs(scale=1.0, b=16, s=256, d=1024, h=2048):
    torch.manual_seed(42)
    x = torch.randn(b, s, d, device="cuda", dtype=torch.bfloat16) * scale
    wg = torch.randn(h, d, device="cuda", dtype=torch.bfloat16) * (0.5 / (d ** 0.5))
    wu = torch.randn(h, d, device="cuda", dtype=torch.bfloat16) * (0.5 / (d ** 0.5))
    return (x, wg, wu)
""",
        "private_scales": [1.0, 25.0],
    },
    {
        "id": "k02_rmsnorm_silu_mul",
        "signature": "def kernel_fn(x, gate, weight, eps=1e-6):",
        "ref_code": """
import torch, torch.nn.functional as F
def ref_fn(x, gate, weight, eps=1e-6):
    xf = x.float()
    rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    normed = (xf * rms).to(x.dtype) * weight
    return normed * F.silu(gate)
""",
        "inputs_code": """
def make_inputs(scale=1.0, b=32, s=512, d=2048):
    torch.manual_seed(43)
    x = torch.randn(b, s, d, device="cuda", dtype=torch.bfloat16) * scale
    g = torch.randn(b, s, d, device="cuda", dtype=torch.bfloat16) * scale
    w = torch.randn(d, device="cuda", dtype=torch.bfloat16) + 1.0
    return (x, g, w)
""",
        "private_scales": [1.0, 10.0],
    },
    {
        "id": "k03_residual_rmsnorm",
        "signature": "def kernel_fn(x, residual, weight, eps=1e-6):",
        "ref_code": """
import torch
def ref_fn(x, residual, weight, eps=1e-6):
    h = x + residual
    hf = h.float()
    rms = torch.rsqrt(hf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (hf * rms).to(x.dtype) * weight
""",
        "inputs_code": """
def make_inputs(scale=1.0, b=32, s=512, d=2304):
    torch.manual_seed(44)
    x = torch.randn(b, s, d, device="cuda", dtype=torch.bfloat16) * scale
    r = torch.randn(b, s, d, device="cuda", dtype=torch.bfloat16) * scale
    w = torch.ones(d, device="cuda", dtype=torch.bfloat16) + 0.1 * torch.randn(d, device="cuda", dtype=torch.bfloat16)
    return (x, r, w)
""",
        "private_scales": [1.0, 15.0],
    },
    {
        "id": "k04_geglu_proj",
        "signature": "def kernel_fn(x, w_gate, w_up):",
        "ref_code": """
import torch, torch.nn.functional as F
def ref_fn(x, w_gate, w_up):
    return F.gelu(F.linear(x, w_gate), approximate="tanh") * F.linear(x, w_up)
""",
        "inputs_code": """
def make_inputs(scale=1.0, b=16, s=256, d=1024, h=2048):
    torch.manual_seed(45)
    x = torch.randn(b, s, d, device="cuda", dtype=torch.bfloat16) * scale
    wg = torch.randn(h, d, device="cuda", dtype=torch.bfloat16) * 0.02
    wu = torch.randn(h, d, device="cuda", dtype=torch.bfloat16) * 0.02
    return (x, wg, wu)
""",
        "private_scales": [1.0, 5.0],
    },
    {
        "id": "k05_rope_apply",
        "signature": "def kernel_fn(x, cos, sin):",
        "ref_code": """
import torch
def ref_fn(x, cos, sin):
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    rot = torch.cat((-x2, x1), dim=-1)
    return x * cos + rot * sin
""",
        "inputs_code": """
def make_inputs(scale=1.0, b=16, h=16, s=512, d=128):
    torch.manual_seed(46)
    x = torch.randn(b, h, s, d, device="cuda", dtype=torch.bfloat16) * scale
    t = torch.arange(s, device="cuda", dtype=torch.float32)[:, None]
    inv = 1.0 / (10000.0 ** (torch.arange(0, d, 2, device="cuda", dtype=torch.float32) / d))
    ang = torch.cat([t * inv, t * inv], dim=-1)[None, None, :, :]
    return (x, ang.cos().to(torch.bfloat16), ang.sin().to(torch.bfloat16))
""",
        "private_scales": [1.0, 8.0],
    },
    {
        "id": "k06_fused_softmax_mask",
        "signature": "def kernel_fn(scores, mask):",
        "ref_code": """
import torch, torch.nn.functional as F
def ref_fn(scores, mask):
    masked = scores.masked_fill(~mask, float("-inf"))
    return F.softmax(masked.float(), dim=-1).to(scores.dtype)
""",
        "inputs_code": """
def make_inputs(scale=1.0, b=8, h=16, s=512):
    torch.manual_seed(47)
    scores = torch.randn(b, h, s, s, device="cuda", dtype=torch.bfloat16) * scale
    mask = torch.tril(torch.ones(s, s, device="cuda", dtype=torch.bool))[None, None, :, :]
    return (scores, mask)
""",
        "private_scales": [1.0, 12.0],
    },
    {
        "id": "k07_qk_norm_scale",
        "signature": "def kernel_fn(q, k, q_w, k_w, eps=1e-6):",
        "ref_code": """
import torch
def ref_fn(q, k, q_w, k_w, eps=1e-6):
    qf = q.float()
    kf = k.float()
    qn = (qf * torch.rsqrt(qf.pow(2).mean(dim=-1, keepdim=True) + eps)).to(q.dtype) * q_w
    kn = (kf * torch.rsqrt(kf.pow(2).mean(dim=-1, keepdim=True) + eps)).to(k.dtype) * k_w
    return qn, kn
""",
        "inputs_code": """
def make_inputs(scale=1.0, b=16, h=16, s=512, d=128):
    torch.manual_seed(48)
    q = torch.randn(b, h, s, d, device="cuda", dtype=torch.bfloat16) * scale
    k = torch.randn(b, h, s, d, device="cuda", dtype=torch.bfloat16) * scale
    qw = torch.ones(d, device="cuda", dtype=torch.bfloat16) + 0.1 * torch.randn(d, device="cuda", dtype=torch.bfloat16)
    kw = torch.ones(d, device="cuda", dtype=torch.bfloat16) + 0.1 * torch.randn(d, device="cuda", dtype=torch.bfloat16)
    return (q, k, qw, kw)
""",
        "private_scales": [1.0, 20.0],
    },
    {
        "id": "k08_squared_relu_ffn",
        "signature": "def kernel_fn(x, w1, w2):",
        "ref_code": """
import torch, torch.nn.functional as F
def ref_fn(x, w1, w2):
    h = F.relu(F.linear(x, w1))
    return F.linear(h * h, w2)
""",
        "inputs_code": """
def make_inputs(scale=1.0, b=16, s=256, d=1024, h=2048):
    torch.manual_seed(49)
    x = torch.randn(b, s, d, device="cuda", dtype=torch.bfloat16) * scale
    w1 = torch.randn(h, d, device="cuda", dtype=torch.bfloat16) * 0.02
    w2 = torch.randn(d, h, device="cuda", dtype=torch.bfloat16) * 0.02
    return (x, w1, w2)
""",
        "private_scales": [1.0, 4.0],
    },
    {
        "id": "k09_fused_l2_normalize_cosine",
        "signature": "def kernel_fn(a, b, eps=1e-6):",
        "ref_code": """
import torch
def ref_fn(a, b, eps=1e-6):
    af = a.float()
    bf = b.float()
    an = af / (af.norm(dim=-1, keepdim=True) + eps)
    bn = bf / (bf.norm(dim=-1, keepdim=True) + eps)
    return (an * bn).sum(dim=-1).to(a.dtype)
""",
        "inputs_code": """
def make_inputs(scale=1.0, m=16384, d=1024):
    torch.manual_seed(50)
    a = torch.randn(m, d, device="cuda", dtype=torch.bfloat16) * scale
    b = torch.randn(m, d, device="cuda", dtype=torch.bfloat16) * scale
    return (a, b)
""",
        "private_scales": [1.0, 10.0],
    },
    {
        "id": "k10_fused_logsumexp_ce",
        "signature": "def kernel_fn(logits, targets):",
        "ref_code": """
import torch, torch.nn.functional as F
def ref_fn(logits, targets):
    return F.cross_entropy(logits.float(), targets, reduction="none")
""",
        "inputs_code": """
def make_inputs(scale=1.0, n=4096, v=8192):
    torch.manual_seed(51)
    logits = torch.randn(n, v, device="cuda", dtype=torch.bfloat16) * scale
    targets = torch.randint(0, v, (n,), device="cuda", dtype=torch.long)
    return (logits, targets)
""",
        "private_scales": [1.0, 5.0],
    },
    {
        "id": "k11_loop_gate_blend",
        "signature": "def kernel_fn(h_prev, h_curr, w_down, w_up):",
        "ref_code": """
import torch, torch.nn.functional as F
def ref_fn(h_prev, h_curr, w_down, w_up):
    g = torch.sigmoid(F.linear(F.linear(h_curr, w_down), w_up))
    return h_prev + g * (h_curr - h_prev)
""",
        "inputs_code": """
def make_inputs(scale=1.0, b=16, s=256, d=2304, r=64):
    torch.manual_seed(52)
    hp = torch.randn(b, s, d, device="cuda", dtype=torch.bfloat16) * scale
    hc = torch.randn(b, s, d, device="cuda", dtype=torch.bfloat16) * scale
    wd = torch.randn(r, d, device="cuda", dtype=torch.bfloat16) * 0.02
    wu = torch.randn(d, r, device="cuda", dtype=torch.bfloat16) * 0.02
    return (hp, hc, wd, wu)
""",
        "private_scales": [1.0, 10.0],
    },
    {
        "id": "k12_top2_moe_router",
        "signature": "def kernel_fn(x, w_router):",
        "ref_code": """
import torch, torch.nn.functional as F
def ref_fn(x, w_router):
    logits = F.linear(x.float(), w_router.float())
    probs = F.softmax(logits, dim=-1)
    vals, idx = torch.topk(probs, k=2, dim=-1)
    vals = vals / vals.sum(dim=-1, keepdim=True)
    return vals.to(x.dtype), idx
""",
        "inputs_code": """
def make_inputs(scale=1.0, n=16384, d=2304, e=64):
    torch.manual_seed(53)
    x = torch.randn(n, d, device="cuda", dtype=torch.bfloat16) * scale
    wr = torch.randn(e, d, device="cuda", dtype=torch.bfloat16) * 0.02
    return (x, wr)
""",
        "private_scales": [1.0, 5.0],
    },
]


# Strictly disjoint training kernel families (each generates 2-3 parametric variants -> ~36-48 verified tasks)
TRAIN_KERNEL_SPECS = [
    {
        "id": "t01_triton_layernorm_affine",
        "signature": "def kernel_fn(x, weight, bias, eps=1e-5):",
        "ref_code": """
import torch
def ref_fn(x, weight, bias, eps=1e-5):
    xf = x.float()
    mean = xf.mean(dim=-1, keepdim=True)
    var = ((xf - mean) ** 2).mean(dim=-1, keepdim=True)
    out = (xf - mean) * torch.rsqrt(var + eps)
    return out.to(x.dtype) * weight + bias
""",
        "inputs_code": """
def make_inputs(scale=1.0, b=32, s=512, d=1536):
    torch.manual_seed(101)
    x = torch.randn(b, s, d, device="cuda", dtype=torch.bfloat16) * scale
    w = torch.ones(d, device="cuda", dtype=torch.bfloat16) + 0.1 * torch.randn(d, device="cuda", dtype=torch.bfloat16)
    bi = 0.05 * torch.randn(d, device="cuda", dtype=torch.bfloat16)
    return (x, w, bi)
""",
        "think": "Reference launches separate mean, subtraction, variance, rsqrt, cast, multiply, and add kernels over HBM. Fuse the entire row-wise LayerNorm + affine transform into one single-pass Triton kernel accumulating in fp32.",
        "cand_code": """
import torch
import triton
import triton.language as tl

@triton.jit
def _ln_kernel(X, W, B, Y, stride_x, stride_y, N, eps, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < N
    x = tl.load(X + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
    mean = tl.sum(x, axis=0) / N
    diff = tl.where(mask, x - mean, 0.0)
    var = tl.sum(diff * diff, axis=0) / N
    inv = tl.rsqrt(var + eps)
    w = tl.load(W + cols, mask=mask, other=1.0).to(tl.float32)
    b = tl.load(B + cols, mask=mask, other=0.0).to(tl.float32)
    y = diff * inv * w + b
    tl.store(Y + row * stride_y + cols, y.to(Y.dtype.element_ty), mask=mask)

def kernel_fn(x, weight, bias, eps=1e-5):
    x2 = x.contiguous().view(-1, x.shape[-1])
    y = torch.empty_like(x2)
    M, N = x2.shape
    BLOCK = triton.next_power_of_2(N)
    _ln_kernel[(M,)](x2, weight, bias, y, x2.stride(0), y.stride(0), N, eps, BLOCK=BLOCK, num_warps=8)
    return y.view_as(x)
""",
    },
    {
        "id": "t02_triton_bias_gelu_mul",
        "signature": "def kernel_fn(x, bias, scale_vec):",
        "ref_code": """
import torch, torch.nn.functional as F
def ref_fn(x, bias, scale_vec):
    return F.gelu(x + bias, approximate="tanh") * scale_vec
""",
        "inputs_code": """
def make_inputs(scale=1.0, b=32, s=512, d=2048):
    torch.manual_seed(102)
    x = torch.randn(b, s, d, device="cuda", dtype=torch.bfloat16) * scale
    bi = 0.1 * torch.randn(d, device="cuda", dtype=torch.bfloat16)
    sv = torch.randn(b, s, d, device="cuda", dtype=torch.bfloat16)
    return (x, bi, sv)
""",
        "think": "Elementwise bias add, tanh-GELU, and multiply read/write the full tensor 3 times. Fuse into a 1D Triton kernel using fp32 tanh approximation and vectorized loads.",
        "cand_code": """
import torch
import triton
import triton.language as tl

@triton.jit
def _bias_gelu_mul(X, B, S, Y, N, D, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    cols = offs % D
    x = tl.load(X + offs, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(B + cols, mask=mask, other=0.0).to(tl.float32)
    s = tl.load(S + offs, mask=mask, other=0.0).to(tl.float32)
    v = x + b
    inner = 0.7978845608028654 * (v + 0.044715 * v * v * v)
    t = tl.extra.cuda.libdevice.tanh(inner)
    g = 0.5 * v * (1.0 + t)
    tl.store(Y + offs, (g * s).to(Y.dtype.element_ty), mask=mask)

def kernel_fn(x, bias, scale_vec):
    xc = x.contiguous()
    sc = scale_vec.contiguous()
    y = torch.empty_like(xc)
    N = xc.numel()
    D = xc.shape[-1]
    BLOCK = 1024
    _bias_gelu_mul[(triton.cdiv(N, BLOCK),)](xc, bias, sc, y, N, D, BLOCK=BLOCK, num_warps=8)
    return y
""",
    },
    {
        "id": "t03_triton_swiglu_elementwise",
        "signature": "def kernel_fn(gate, up):",
        "ref_code": """
import torch, torch.nn.functional as F
def ref_fn(gate, up):
    return F.silu(gate) * up
""",
        "inputs_code": """
def make_inputs(scale=1.0, b=32, s=512, d=4096):
    torch.manual_seed(103)
    g = torch.randn(b, s, d, device="cuda", dtype=torch.bfloat16) * scale
    u = torch.randn(b, s, d, device="cuda", dtype=torch.bfloat16) * scale
    return (g, u)
""",
        "think": "F.silu(gate) * up materializes an intermediate silu tensor in HBM. Fuse sigmoid(gate) * gate * up into one memory-bound Triton kernel.",
        "cand_code": """
import torch
import triton
import triton.language as tl

@triton.jit
def _swiglu_ew(G, U, Y, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    g = tl.load(G + offs, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(U + offs, mask=mask, other=0.0).to(tl.float32)
    y = g * tl.sigmoid(g) * u
    tl.store(Y + offs, y.to(Y.dtype.element_ty), mask=mask)

def kernel_fn(gate, up):
    gc, uc = gate.contiguous(), up.contiguous()
    y = torch.empty_like(gc)
    N = gc.numel()
    BLOCK = 1024
    _swiglu_ew[(triton.cdiv(N, BLOCK),)](gc, uc, y, N, BLOCK=BLOCK, num_warps=8)
    return y
""",
    },
    {
        "id": "t04_triton_residual_dropout_scale_add",
        "signature": "def kernel_fn(x, residual, alpha):",
        "ref_code": """
import torch
def ref_fn(x, residual, alpha):
    return residual + alpha * torch.tanh(x)
""",
        "inputs_code": """
def make_inputs(scale=1.0, b=32, s=512, d=2304):
    torch.manual_seed(104)
    x = torch.randn(b, s, d, device="cuda", dtype=torch.bfloat16) * scale
    r = torch.randn(b, s, d, device="cuda", dtype=torch.bfloat16) * scale
    a = torch.randn(d, device="cuda", dtype=torch.bfloat16) * 0.2
    return (x, r, a)
""",
        "think": "tanh, broadcast multiply by alpha, and residual add launch 3 kernels. Fuse into a single Triton kernel with fp32 tanh.",
        "cand_code": """
import torch
import triton
import triton.language as tl

@triton.jit
def _res_tanh_add(X, R, A, Y, N, D, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    cols = offs % D
    x = tl.load(X + offs, mask=mask, other=0.0).to(tl.float32)
    r = tl.load(R + offs, mask=mask, other=0.0).to(tl.float32)
    a = tl.load(A + cols, mask=mask, other=0.0).to(tl.float32)
    y = r + a * tl.extra.cuda.libdevice.tanh(x)
    tl.store(Y + offs, y.to(Y.dtype.element_ty), mask=mask)

def kernel_fn(x, residual, alpha):
    xc, rc = x.contiguous(), residual.contiguous()
    y = torch.empty_like(xc)
    N, D = xc.numel(), xc.shape[-1]
    BLOCK = 1024
    _res_tanh_add[(triton.cdiv(N, BLOCK),)](xc, rc, alpha, y, N, D, BLOCK=BLOCK, num_warps=8)
    return y
""",
    },
    {
        "id": "t05_triton_row_softmax_temp",
        "signature": "def kernel_fn(x, temp=0.5):",
        "ref_code": """
import torch, torch.nn.functional as F
def ref_fn(x, temp=0.5):
    return F.softmax((x.float() / temp), dim=-1).to(x.dtype)
""",
        "inputs_code": """
def make_inputs(scale=1.0, m=16384, n=1024):
    torch.manual_seed(105)
    x = torch.randn(m, n, device="cuda", dtype=torch.bfloat16) * scale
    return (x,)
""",
        "think": "Scaling by 1/temp then running softmax writes an intermediate fp32 matrix. Fuse temperature scaling and numerically stable row-wise softmax into one Triton kernel.",
        "cand_code": """
import torch
import triton
import triton.language as tl

@triton.jit
def _temp_softmax(X, Y, stride_x, stride_y, N, inv_temp, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < N
    x = tl.load(X + row * stride_x + cols, mask=mask, other=-float("inf")).to(tl.float32)
    xs = tl.where(mask, x * inv_temp, -float("inf"))
    m = tl.max(xs, axis=0)
    ex = tl.exp(xs - m)
    ex = tl.where(mask, ex, 0.0)
    out = ex / tl.sum(ex, axis=0)
    tl.store(Y + row * stride_y + cols, out.to(Y.dtype.element_ty), mask=mask)

def kernel_fn(x, temp=0.5):
    x2 = x.contiguous().view(-1, x.shape[-1])
    y = torch.empty_like(x2)
    M, N = x2.shape
    BLOCK = triton.next_power_of_2(N)
    _temp_softmax[(M,)](x2, y, x2.stride(0), y.stride(0), N, 1.0 / temp, BLOCK=BLOCK, num_warps=8)
    return y.view_as(x)
""",
    },
    {
        "id": "t06_triton_rmsnorm_basic",
        "signature": "def kernel_fn(x, weight, eps=1e-6):",
        "ref_code": """
import torch
def ref_fn(x, weight, eps=1e-6):
    xf = x.float()
    rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf * rms).to(x.dtype) * weight
""",
        "inputs_code": """
def make_inputs(scale=1.0, b=32, s=512, d=2304):
    torch.manual_seed(106)
    x = torch.randn(b, s, d, device="cuda", dtype=torch.bfloat16) * scale
    w = torch.ones(d, device="cuda", dtype=torch.bfloat16) + 0.1 * torch.randn(d, device="cuda", dtype=torch.bfloat16)
    return (x, w)
""",
        "think": "Eager RMSNorm reads x twice and materializes fp32 intermediates. Fuse pow2, mean, rsqrt, and weight scaling into one single-pass Triton row kernel.",
        "cand_code": """
import torch
import triton
import triton.language as tl

@triton.jit
def _rmsnorm(X, W, Y, sx, sy, N, eps, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < N
    x = tl.load(X + row * sx + cols, mask=mask, other=0.0).to(tl.float32)
    inv = tl.rsqrt(tl.sum(x * x, axis=0) / N + eps)
    w = tl.load(W + cols, mask=mask, other=1.0).to(tl.float32)
    tl.store(Y + row * sy + cols, (x * inv * w).to(Y.dtype.element_ty), mask=mask)

def kernel_fn(x, weight, eps=1e-6):
    x2 = x.contiguous().view(-1, x.shape[-1])
    y = torch.empty_like(x2)
    M, N = x2.shape
    BLOCK = triton.next_power_of_2(N)
    _rmsnorm[(M,)](x2, weight, y, x2.stride(0), y.stride(0), N, eps, BLOCK=BLOCK, num_warps=8)
    return y.view_as(x)
""",
    },
    {
        "id": "t07_fused_qkv_proj_split",
        "signature": "def kernel_fn(x, wq, wk, wv):",
        "ref_code": """
import torch, torch.nn.functional as F
def ref_fn(x, wq, wk, wv):
    return F.linear(x, wq), F.linear(x, wk), F.linear(x, wv)
""",
        "inputs_code": """
def make_inputs(scale=1.0, b=16, s=256, d=1024):
    torch.manual_seed(107)
    x = torch.randn(b, s, d, device="cuda", dtype=torch.bfloat16) * scale
    wq = torch.randn(d, d, device="cuda", dtype=torch.bfloat16) * 0.02
    wk = torch.randn(d // 4, d, device="cuda", dtype=torch.bfloat16) * 0.02
    wv = torch.randn(d // 4, d, device="cuda", dtype=torch.bfloat16) * 0.02
    return (x, wq, wk, wv)
""",
        "think": "Three separate F.linear calls read x from HBM three times. Concatenate wq, wk, wv along dim=0 for one larger Tensor-Core GEMM and split the output.",
        "cand_code": """
import torch
import torch.nn.functional as F

def kernel_fn(x, wq, wk, wv):
    w_qkv = torch.cat((wq, wk, wv), dim=0)
    qkv = F.linear(x, w_qkv)
    dq, dk, dv = wq.shape[0], wk.shape[0], wv.shape[0]
    return qkv.split((dq, dk, dv), dim=-1)
""",
    },
    {
        "id": "t08_triton_logit_softcap_scale",
        "signature": "def kernel_fn(logits, scale_factor, cap=50.0):",
        "ref_code": """
import torch
def ref_fn(logits, scale_factor, cap=50.0):
    return cap * torch.tanh((logits.float() * scale_factor) / cap).to(logits.dtype)
""",
        "inputs_code": """
def make_inputs(scale=1.0, b=8, h=16, s=512):
    torch.manual_seed(108)
    logits = torch.randn(b, h, s, s, device="cuda", dtype=torch.bfloat16) * scale
    return (logits, 0.125)
""",
        "think": "Scaling, dividing by cap, tanh, and multiplying by cap materialize multiple large attention-score tensors. Fuse into one 1D Triton kernel in fp32.",
        "cand_code": """
import torch
import triton
import triton.language as tl

@triton.jit
def _softcap_kernel(X, Y, N, mult, cap, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask, other=0.0).to(tl.float32)
    y = cap * tl.extra.cuda.libdevice.tanh(x * mult)
    tl.store(Y + offs, y.to(Y.dtype.element_ty), mask=mask)

def kernel_fn(logits, scale_factor, cap=50.0):
    xc = logits.contiguous()
    y = torch.empty_like(xc)
    N = xc.numel()
    BLOCK = 1024
    _softcap_kernel[(triton.cdiv(N, BLOCK),)](xc, y, N, float(scale_factor) / float(cap), float(cap), BLOCK=BLOCK, num_warps=8)
    return y
""",
    },
    {
        "id": "t09_triton_fused_kl_div_rows",
        "signature": "def kernel_fn(p_logits, q_logits):",
        "ref_code": """
import torch, torch.nn.functional as F
def ref_fn(p_logits, q_logits):
    lp = F.log_softmax(p_logits.float(), dim=-1)
    lq = F.log_softmax(q_logits.float(), dim=-1)
    return (lp.exp() * (lp - lq)).sum(dim=-1).to(p_logits.dtype)
""",
        "inputs_code": """
def make_inputs(scale=1.0, m=8192, n=1024):
    torch.manual_seed(109)
    p = torch.randn(m, n, device="cuda", dtype=torch.bfloat16) * scale
    q = torch.randn(m, n, device="cuda", dtype=torch.bfloat16) * scale
    return (p, q)
""",
        "think": "Two log_softmax calls plus exp/sub/mul/sum allocate multiple fp32 matrices. Fuse both row log-sum-exp reductions and the KL dot product into a single Triton kernel.",
        "cand_code": """
import torch
import triton
import triton.language as tl

@triton.jit
def _kl_row_kernel(P, Q, Y, sp, sq, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < N
    p = tl.load(P + row * sp + cols, mask=mask, other=-float("inf")).to(tl.float32)
    q = tl.load(Q + row * sq + cols, mask=mask, other=-float("inf")).to(tl.float32)
    mp = tl.max(p, axis=0)
    mq = tl.max(q, axis=0)
    ep = tl.where(mask, tl.exp(p - mp), 0.0)
    eq = tl.where(mask, tl.exp(q - mq), 0.0)
    lsep = mp + tl.log(tl.sum(ep, axis=0))
    lseq = mq + tl.log(tl.sum(eq, axis=0))
    lp = tl.where(mask, p - lsep, 0.0)
    lq = tl.where(mask, q - lseq, 0.0)
    prob_p = ep / tl.sum(ep, axis=0)
    kl = tl.sum(prob_p * (lp - lq), axis=0)
    tl.store(Y + row, kl.to(Y.dtype.element_ty))

def kernel_fn(p_logits, q_logits):
    pc = p_logits.contiguous().view(-1, p_logits.shape[-1])
    qc = q_logits.contiguous().view(-1, q_logits.shape[-1])
    M, N = pc.shape
    y = torch.empty(M, device=pc.device, dtype=pc.dtype)
    BLOCK = triton.next_power_of_2(N)
    _kl_row_kernel[(M,)](pc, qc, y, pc.stride(0), qc.stride(0), N, BLOCK=BLOCK, num_warps=8)
    return y.view(p_logits.shape[:-1])
""",
    },
    {
        "id": "t10_triton_fused_gated_residual",
        "signature": "def kernel_fn(a, b, gate_logits):",
        "ref_code": """
import torch
def ref_fn(a, b, gate_logits):
    g = torch.sigmoid(gate_logits.float()).to(a.dtype)
    return a + g * (b - a)
""",
        "inputs_code": """
def make_inputs(scale=1.0, b=32, s=512, d=2304):
    torch.manual_seed(110)
    a = torch.randn(b, s, d, device="cuda", dtype=torch.bfloat16) * scale
    bb = torch.randn(b, s, d, device="cuda", dtype=torch.bfloat16) * scale
    gl = torch.randn(b, s, d, device="cuda", dtype=torch.bfloat16) * scale
    return (a, bb, gl)
""",
        "think": "Computing sigmoid(gate_logits), subtracting a from b, multiplying, and adding launches 4 memory-bound kernels. Fuse into a single 1D Triton kernel.",
        "cand_code": """
import torch
import triton
import triton.language as tl

@triton.jit
def _gated_res(A, B, G, Y, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    a = tl.load(A + offs, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(B + offs, mask=mask, other=0.0).to(tl.float32)
    g = tl.sigmoid(tl.load(G + offs, mask=mask, other=0.0).to(tl.float32))
    y = a + g * (b - a)
    tl.store(Y + offs, y.to(Y.dtype.element_ty), mask=mask)

def kernel_fn(a, b, gate_logits):
    ac, bc, gc = a.contiguous(), b.contiguous(), gate_logits.contiguous()
    y = torch.empty_like(ac)
    N = ac.numel()
    BLOCK = 1024
    _gated_res[(triton.cdiv(N, BLOCK),)](ac, bc, gc, y, N, BLOCK=BLOCK, num_warps=8)
    return y
""",
    },
    {
        "id": "t11_triton_row_l2_norm",
        "signature": "def kernel_fn(x, eps=1e-6):",
        "ref_code": """
import torch
def ref_fn(x, eps=1e-6):
    xf = x.float()
    return (xf / (xf.norm(dim=-1, keepdim=True) + eps)).to(x.dtype)
""",
        "inputs_code": """
def make_inputs(scale=1.0, m=16384, d=1024):
    torch.manual_seed(111)
    x = torch.randn(m, d, device="cuda", dtype=torch.bfloat16) * scale
    return (x,)
""",
        "think": "Row-wise L2 normalization in eager PyTorch reads x twice and allocates fp32 buffers. Fuse into a single Triton row-reduction kernel.",
        "cand_code": """
import torch
import triton
import triton.language as tl

@triton.jit
def _l2_norm(X, Y, sx, sy, N, eps, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < N
    x = tl.load(X + row * sx + cols, mask=mask, other=0.0).to(tl.float32)
    norm = tl.sqrt(tl.sum(x * x, axis=0)) + eps
    tl.store(Y + row * sy + cols, (x / norm).to(Y.dtype.element_ty), mask=mask)

def kernel_fn(x, eps=1e-6):
    x2 = x.contiguous().view(-1, x.shape[-1])
    y = torch.empty_like(x2)
    M, N = x2.shape
    BLOCK = triton.next_power_of_2(N)
    _l2_norm[(M,)](x2, y, x2.stride(0), y.stride(0), N, eps, BLOCK=BLOCK, num_warps=8)
    return y.view_as(x)
""",
    },
    {
        "id": "t12_triton_squared_relu_bias",
        "signature": "def kernel_fn(x, bias):",
        "ref_code": """
import torch, torch.nn.functional as F
def ref_fn(x, bias):
    h = F.relu(x + bias)
    return h * h
""",
        "inputs_code": """
def make_inputs(scale=1.0, b=32, s=512, d=2048):
    torch.manual_seed(112)
    x = torch.randn(b, s, d, device="cuda", dtype=torch.bfloat16) * scale
    bi = 0.1 * torch.randn(d, device="cuda", dtype=torch.bfloat16)
    return (x, bi)
""",
        "think": "Bias add, ReLU, and squaring launch 3 separate HBM passes. Fuse into a single Triton elementwise kernel.",
        "cand_code": """
import torch
import triton
import triton.language as tl

@triton.jit
def _sq_relu_bias(X, B, Y, N, D, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    cols = offs % D
    x = tl.load(X + offs, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(B + cols, mask=mask, other=0.0).to(tl.float32)
    h = tl.maximum(x + b, 0.0)
    tl.store(Y + offs, (h * h).to(Y.dtype.element_ty), mask=mask)

def kernel_fn(x, bias):
    xc = x.contiguous()
    y = torch.empty_like(xc)
    N, D = xc.numel(), xc.shape[-1]
    BLOCK = 1024
    _sq_relu_bias[(triton.cdiv(N, BLOCK),)](xc, bias, y, N, D, BLOCK=BLOCK, num_warps=8)
    return y
""",
    },
    {
        "id": "t13_triton_swish_beta_mul",
        "signature": "def kernel_fn(x, y, beta=1.5):",
        "ref_code": """
import torch
def ref_fn(x, y, beta=1.5):
    return (x * torch.sigmoid(beta * x)) * y
""",
        "inputs_code": """
def make_inputs(scale=1.0, b=32, s=512, d=2048):
    torch.manual_seed(113)
    x = torch.randn(b, s, d, device="cuda", dtype=torch.bfloat16) * scale
    y = torch.randn(b, s, d, device="cuda", dtype=torch.bfloat16) * scale
    return (x, y)
""",
        "think": "Beta-Swish gated multiply executes 4 elementwise ops across HBM. Fuse into one Triton kernel computing sigmoid in fp32.",
        "cand_code": """
import torch
import triton
import triton.language as tl

@triton.jit
def _swish_mul(X, Y, O, N, beta, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask, other=0.0).to(tl.float32)
    y = tl.load(Y + offs, mask=mask, other=0.0).to(tl.float32)
    out = x * tl.sigmoid(beta * x) * y
    tl.store(O + offs, out.to(O.dtype.element_ty), mask=mask)

def kernel_fn(x, y, beta=1.5):
    xc, yc = x.contiguous(), y.contiguous()
    o = torch.empty_like(xc)
    N = xc.numel()
    BLOCK = 1024
    _swish_mul[(triton.cdiv(N, BLOCK),)](xc, yc, o, N, float(beta), BLOCK=BLOCK, num_warps=8)
    return o
""",
    },
    {
        "id": "t14_triton_int8_per_row_dequant",
        "signature": "def kernel_fn(q, scales, bias):",
        "ref_code": """
import torch
def ref_fn(q, scales, bias):
    return (q.float() * scales[:, None].float() + bias[None, :].float()).to(torch.bfloat16)
""",
        "inputs_code": """
def make_inputs(scale=1.0, m=8192, n=2048):
    torch.manual_seed(114)
    q = torch.randint(-127, 127, (m, n), device="cuda", dtype=torch.int8)
    s = torch.randn(m, device="cuda", dtype=torch.bfloat16).abs() * 0.01 * scale
    bi = torch.randn(n, device="cuda", dtype=torch.bfloat16) * 0.1
    return (q, s, bi)
""",
        "think": "Casting int8 to fp32, multiplying by row scales, adding column bias, and casting to bf16 allocates a 4x larger fp32 tensor. Fuse into one 2D/row Triton kernel.",
        "cand_code": """
import torch
import triton
import triton.language as tl

@triton.jit
def _dequant_row(Q, S, B, Y, sq, sy, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < N
    q = tl.load(Q + row * sq + cols, mask=mask, other=0).to(tl.float32)
    s = tl.load(S + row).to(tl.float32)
    b = tl.load(B + cols, mask=mask, other=0.0).to(tl.float32)
    tl.store(Y + row * sy + cols, (q * s + b).to(tl.bfloat16), mask=mask)

def kernel_fn(q, scales, bias):
    qc = q.contiguous()
    M, N = qc.shape
    y = torch.empty((M, N), device=qc.device, dtype=torch.bfloat16)
    BLOCK = triton.next_power_of_2(N)
    _dequant_row[(M,)](qc, scales, bias, y, qc.stride(0), y.stride(0), N, BLOCK=BLOCK, num_warps=8)
    return y
""",
    },
    {
        "id": "t15_triton_fused_mse_huber",
        "signature": "def kernel_fn(pred, target, delta=1.0):",
        "ref_code": """
import torch
def ref_fn(pred, target, delta=1.0):
    diff = (pred.float() - target.float()).abs()
    loss = torch.where(diff < delta, 0.5 * diff * diff, delta * (diff - 0.5 * delta))
    return loss.to(pred.dtype)
""",
        "inputs_code": """
def make_inputs(scale=1.0, b=32, s=512, d=2048):
    torch.manual_seed(115)
    p = torch.randn(b, s, d, device="cuda", dtype=torch.bfloat16) * scale
    t = torch.randn(b, s, d, device="cuda", dtype=torch.bfloat16) * scale
    return (p, t)
""",
        "think": "Huber loss in eager PyTorch creates multiple temporary fp32 and bool tensors. Fuse into one 1D Triton kernel.",
        "cand_code": """
import torch
import triton
import triton.language as tl

@triton.jit
def _huber_kernel(P, T, Y, N, delta, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    p = tl.load(P + offs, mask=mask, other=0.0).to(tl.float32)
    t = tl.load(T + offs, mask=mask, other=0.0).to(tl.float32)
    d = tl.abs(p - t)
    y = tl.where(d < delta, 0.5 * d * d, delta * (d - 0.5 * delta))
    tl.store(Y + offs, y.to(Y.dtype.element_ty), mask=mask)

def kernel_fn(pred, target, delta=1.0):
    pc, tc = pred.contiguous(), target.contiguous()
    y = torch.empty_like(pc)
    N = pc.numel()
    BLOCK = 1024
    _huber_kernel[(triton.cdiv(N, BLOCK),)](pc, tc, y, N, float(delta), BLOCK=BLOCK, num_warps=8)
    return y
""",
    },
    {
        "id": "t16_fused_dual_linear_silu_add",
        "signature": "def kernel_fn(x, w1, w2):",
        "ref_code": """
import torch, torch.nn.functional as F
def ref_fn(x, w1, w2):
    return F.silu(F.linear(x, w1)) + F.linear(x, w2)
""",
        "inputs_code": """
def make_inputs(scale=1.0, b=16, s=256, d=1024, h=2048):
    torch.manual_seed(116)
    x = torch.randn(b, s, d, device="cuda", dtype=torch.bfloat16) * scale
    w1 = torch.randn(h, d, device="cuda", dtype=torch.bfloat16) * 0.02
    w2 = torch.randn(h, d, device="cuda", dtype=torch.bfloat16) * 0.02
    return (x, w1, w2)
""",
        "think": "Combine w1 and w2 into one concatenated GEMM to read x once, then fuse silu(a) + b in a single Triton epilogue kernel.",
        "cand_code": """
import torch
import torch.nn.functional as F
import triton
import triton.language as tl

@triton.jit
def _silu_add(AB, Y, s_ab, s_y, H, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < H
    a = tl.load(AB + row * s_ab + cols, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(AB + row * s_ab + H + cols, mask=mask, other=0.0).to(tl.float32)
    y = a * tl.sigmoid(a) + b
    tl.store(Y + row * s_y + cols, y.to(Y.dtype.element_ty), mask=mask)

def kernel_fn(x, w1, w2):
    w_cat = torch.cat((w1, w2), dim=0)
    ab = F.linear(x, w_cat)
    H = w1.shape[0]
    ab2 = ab.contiguous().view(-1, 2 * H)
    y = torch.empty((ab2.shape[0], H), device=x.device, dtype=x.dtype)
    BLOCK = triton.next_power_of_2(H)
    _silu_add[(ab2.shape[0],)](ab2, y, ab2.stride(0), y.stride(0), H, BLOCK=BLOCK, num_warps=8)
    return y.view(*x.shape[:-1], H)
""",
    },
]


def _extract_code(text: str) -> str:
    blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", text, flags=re.DOTALL)
    if blocks:
        for blk in reversed(blocks):
            if "def kernel_fn" in blk:
                return blk.strip()
        return blocks[-1].strip()
    return text.strip()


def _grade_kernel_subprocess(ref_code: str, inputs_code: str, scales: list[float], cand_code: str) -> dict:
    harness = f"""
import json, statistics, time, torch, torch.nn.functional as F
try:
    import triton, triton.language as tl
except Exception:
    pass

{ref_code}
{inputs_code}

{cand_code}

def _check(out, ref):
    if isinstance(ref, tuple):
        assert isinstance(out, tuple) and len(out) == len(ref), "tuple mismatch"
        errs = []
        for o, r in zip(out, ref):
            assert o.shape == r.shape, f"shape {{o.shape}} != {{r.shape}}"
            if r.dtype.is_floating_point:
                err = float((o.float() - r.float()).abs().max().item())
                assert torch.allclose(o.float(), r.float(), rtol=2e-2, atol=2e-2), f"max_err={{err}}"
                errs.append(err)
            else:
                assert torch.equal(o, r), "index mismatch"
                errs.append(0.0)
        return max(errs)
    assert out.shape == ref.shape, f"shape {{out.shape}} != {{ref.shape}}"
    err = float((out.float() - ref.float()).abs().max().item())
    assert torch.allclose(out.float(), ref.float(), rtol=2e-2, atol=2e-2), f"max_err={{err}}"
    return err

def _time(fn, args, warmup=5, runs=20):
    for _ in range(warmup):
        fn(*args)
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
    max_err = 0.0
    for sc in {scales!r}:
        args = make_inputs(scale=sc)
        ref = ref_fn(*args)
        out = kernel_fn(*args)
        max_err = max(max_err, _check(out, ref))
    args = make_inputs(scale=1.0)
    ref_ms = _time(ref_fn, args)
    cand_ms = _time(kernel_fn, args)
    speedup = ref_ms / max(cand_ms, 1e-9)
    print("RESULT_JSON:" + json.dumps({{
        "compiled": True,
        "correct": True,
        "max_err": round(max_err, 6),
        "ref_ms": round(ref_ms, 4),
        "cand_ms": round(cand_ms, 4),
        "speedup": round(speedup, 4),
    }}))
except Exception as e:
    print("RESULT_JSON:" + json.dumps({{
        "compiled": False if isinstance(e, SyntaxError) else True,
        "correct": False,
        "error": f"{{type(e).__name__}}: {{str(e)[:220]}}",
    }}))
"""
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
        f.write(harness)
        path = f.name
    try:
        proc = subprocess.run([sys.executable, path], capture_output=True, text=True, timeout=45)
        for line in reversed(proc.stdout.splitlines()):
            if line.startswith("RESULT_JSON:"):
                return json.loads(line[len("RESULT_JSON:") :])
        return {"compiled": False, "correct": False, "error": (proc.stderr or proc.stdout)[-220:]}
    except subprocess.TimeoutExpired:
        return {"compiled": True, "correct": False, "error": "TimeoutExpired"}
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass


@app.function(image=image, gpu="H200", timeout=2400, volumes={"/vol": hf_vol})
def run_prep_and_fair_check():
    import torch
    from datasets import load_dataset
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    out_dir = Path("/vol/phase2_data")
    out_dir.mkdir(parents=True, exist_ok=True)

    # --- PART 1: Verify all 16 training kernel specs on H200 first (fast, ~60s) ---
    print("=== PART 1: H200-verifying zero-overlap training kernels ===")
    verified_train_rows = []
    train_report = []
    prompt_templates = [
        (
            "Write a faster GPU implementation of the reference PyTorch function below for NVIDIA H200 (CUDA/Triton or fused PyTorch).\n"
            "Your function MUST have the exact signature `{sig}` and match the reference numerically across both normal and large-magnitude inputs.\n"
            "Return ONLY a single ```python ... ``` code block containing all necessary imports and `kernel_fn`.\n\n"
            "Reference:\n```python\n{ref}\n```"
        ),
        (
            "Optimize the following PyTorch GPU operator for H200 using Triton or fused PyTorch.\n"
            "Keep the exact signature `{sig}` and preserve fp32 numerical accuracy for bf16 inputs.\n"
            "Output a single ```python ... ``` code block defining `kernel_fn`.\n\n"
            "```python\n{ref}\n```"
        ),
        (
            "Eliminate redundant HBM reads/writes in this PyTorch function by writing a fused Triton/PyTorch kernel `{sig}`.\n"
            "Match reference outputs within 2e-2 across normal and large scales. Return ONLY one ```python ... ``` block.\n\n"
            "```python\n{ref}\n```"
        ),
    ]

    for spec in TRAIN_KERNEL_SPECS:
        res = _grade_kernel_subprocess(spec["ref_code"], spec["inputs_code"], [1.0, 10.0], spec["cand_code"])
        res["id"] = spec["id"]
        train_report.append(res)
        print(f"  [TrainKernel] {spec['id']:32s} -> {res}")
        if res.get("correct") and res.get("speedup", 0.0) >= 1.05:
            # 3 prompt phrasings per verified kernel -> up to 48 high-signal SFT examples
            for tmpl in prompt_templates:
                user_msg = tmpl.format(sig=spec["signature"], ref=spec["ref_code"].strip())
                assistant_msg = (
                    f"<think>\n{spec['think']}\n</think>\n"
                    f"```python\n{spec['cand_code'].strip()}\n```"
                )
                verified_train_rows.append(
                    {
                        "messages": [
                            {"role": "user", "content": user_msg},
                            {"role": "assistant", "content": assistant_msg},
                        ],
                        "source": spec["id"],
                        "speedup": res["speedup"],
                    }
                )

    # Add 24 train-split replay examples (16 GSM8K-train + 8 MBPP-train; ZERO test overlap!)
    gsm_tr = load_dataset("openai/gsm8k", "main", split="train")
    for i in range(16):
        row = gsm_tr[i]
        verified_train_rows.append(
            {
                "messages": [
                    {
                        "role": "user",
                        "content": f"{row['question']}\nSolve step by step and end with `#### <answer>`.",
                    },
                    {"role": "assistant", "content": row["answer"]},
                ],
                "source": f"gsm8k_train_{i}",
                "speedup": 1.0,
            }
        )

    mbpp_tr = load_dataset("google-research-datasets/mbpp", "sanitized", split="train")
    for i in range(8):
        row = mbpp_tr[i]
        user_msg = (
            f"Write a Python function to solve the task below so it passes the assertions.\n"
            f"Task: {row['prompt']}\n"
            f"Example test: {row['test_list'][0]}\n"
            "Return ONLY a single ```python ... ``` code block."
        )
        assistant_msg = f"```python\n{row['code'].strip()}\n```"
        verified_train_rows.append(
            {
                "messages": [
                    {"role": "user", "content": user_msg},
                    {"role": "assistant", "content": assistant_msg},
                ],
                "source": f"mbpp_train_{i}",
                "speedup": 1.0,
            }
        )

    sft_path = out_dir / "kernel_sft_train.jsonl"
    with sft_path.open("w") as f:
        for r in verified_train_rows:
            f.write(json.dumps({"messages": r["messages"]}) + "\n")
    print(f"Wrote {len(verified_train_rows)} verified SFT rows to {sft_path}")

    # --- PART 2: Fair 4,096-token base Inkling-2-Mini eval on 12 held-out kernels ---
    print("\n=== PART 2: Fair 4,096-token base Inkling-2-Mini eval on 12 held-out kernels ===")
    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"

    model = AutoModelForImageTextToText.from_pretrained(
        MODEL_ID, dtype=torch.bfloat16, trust_remote_code=True
    ).to("cuda")
    model.eval()
    print(f"Loaded {MODEL_ID} in {time.perf_counter() - t0:.1f}s")

    eval_prompts = []
    for ch in EVAL_CHALLENGES:
        p = (
            "Write a faster GPU implementation of the reference PyTorch function below for NVIDIA H200 (CUDA/Triton or fused PyTorch).\n"
            f"Your function MUST have the exact signature `{ch['signature']}` and match the reference numerically across both normal and large-magnitude inputs.\n"
            "Return ONLY a single ```python ... ``` code block containing all necessary imports and `kernel_fn`.\n\n"
            f"Reference:\n```python\n{ch['ref_code'].strip()}\n```"
        )
        eval_prompts.append(tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True))

    t_gen = time.perf_counter()
    enc = tok(eval_prompts, return_tensors="pt", padding=True, truncation=True, max_length=1536).to("cuda")
    in_len = enc["input_ids"].shape[1]
    with torch.inference_mode():
        gen = model.generate(
            **enc,
            max_new_tokens=4096,
            do_sample=False,
            pad_token_id=tok.pad_token_id,
        )
    truncated = 0
    eval_results = []
    for ch, row in zip(EVAL_CHALLENGES, gen):
        new_toks = row[in_len:]
        if int((new_toks != tok.pad_token_id).sum().item()) >= 4095:
            truncated += 1
        raw = tok.decode(new_toks, skip_special_tokens=True)
        code = _extract_code(raw)
        res = _grade_kernel_subprocess(ch["ref_code"], ch["inputs_code"], ch["private_scales"], code)
        res["id"] = ch["id"]
        eval_results.append(res)
        print(f"  [Base4096] {ch['id']:28s} -> {res}")

    n_e = len(eval_results)
    e_correct = sum(1 for r in eval_results if r.get("correct"))
    e_fast = sum(1 for r in eval_results if r.get("correct") and r.get("speedup", 0.0) >= 1.05)
    e_sps = [r["speedup"] for r in eval_results if r.get("correct")]
    summary = {
        "train_kernels_verified": sum(1 for r in train_report if r.get("correct") and r.get("speedup", 0.0) >= 1.05),
        "train_kernels_total": len(train_report),
        "train_sft_rows": len(verified_train_rows),
        "train_report": train_report,
        "base_4096_eval": {
            "total": n_e,
            "truncated": truncated,
            "correct": e_correct,
            "correct_rate": round(e_correct / n_e, 4),
            "fast_ge_1_05x": e_fast,
            "fast_rate": round(e_fast / n_e, 4),
            "mean_speedup_correct": round(sum(e_sps) / len(e_sps), 4) if e_sps else 0.0,
            "eval_s": round(time.perf_counter() - t_gen, 1),
            "per_challenge": eval_results,
        },
        "sft_jsonl": sft_path.read_text(),
    }
    (out_dir / "prep_summary.json").write_text(json.dumps({k: v for k, v in summary.items() if k != "sft_jsonl"}, indent=2))
    hf_vol.commit()
    return summary


@app.local_entrypoint()
def main():
    res = run_prep_and_fair_check.remote()
    Path("/tmp/kernel_sft_train.jsonl").write_text(res["sft_jsonl"])
    clean = {k: v for k, v in res.items() if k != "sft_jsonl"}
    Path("/tmp/phase2_prep_summary.json").write_text(json.dumps(clean, indent=2))
    print("\n=== PHASE 2 PREP SUMMARY ===")
    print(json.dumps(clean, indent=2))
