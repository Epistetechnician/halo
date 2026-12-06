# ruff: noqa
"""Generate & H200-verify SFT-v2 training corpus (t01..t28, ZERO overlap with k01..k12)
+ 32 GSM8K-train + 12 MBPP-train replay examples.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import modal

APP_NAME = "halo-phase2-sft-v2-data"
HALO_IMAGE = "public.ecr.aws/whitecircle/halo:hopper"

app = modal.App(APP_NAME)
hf_vol = modal.Volume.from_name("halo-hf-cache", create_if_missing=True)

image = (
    modal.Image.from_registry(HALO_IMAGE)
    .env(
        {
            "HF_HOME": "/vol/hf",
            "HF_DATASETS_CACHE": "/vol/hf/datasets",
            "TOKENIZERS_PARALLELISM": "false",
        }
    )
    .add_local_file("/tmp/modal_phase2_prep_and_verify.py", remote_path="/root/prep_mod.py")
)

NEW_TRAIN_SPECS = [
    {
        "id": "t17_4d_scale_bias_softmax",
        "signature": "def kernel_fn(x, bias):",
        "ref_code": """
import torch, torch.nn.functional as F
def ref_fn(x, bias):
    return F.softmax((x.float() * 0.125 + bias.float()), dim=-1).to(x.dtype)
""",
        "inputs_code": """
def make_inputs(scale=1.0, b=4, h=8, s=256):
    torch.manual_seed(201)
    x = torch.randn(b, h, s, s, device="cuda", dtype=torch.bfloat16) * scale
    bi = torch.randn(1, h, 1, s, device="cuda", dtype=torch.bfloat16) * 0.1
    return (x, bi)
""",
        "think": "Flatten 4D (B, H, S, S) into rows of length S, fuse scale + broadcasted head bias + numerically stable row softmax in one Triton kernel in float32, then reshape back to original 4D shape.",
        "cand_code": """
import torch
import triton
import triton.language as tl

@triton.jit
def _scale_bias_softmax_kernel(x_ptr, b_ptr, y_ptr, H, S, N: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    h_idx = (row // S) % H
    cols = tl.arange(0, BLOCK)
    mask = cols < N
    x = tl.load(x_ptr + row * N + cols, mask=mask, other=-1e9).to(tl.float32)
    b = tl.load(b_ptr + h_idx * N + cols, mask=mask, other=0.0).to(tl.float32)
    v = tl.where(mask, x * 0.125 + b, -float("inf"))
    v = v - tl.max(v, axis=0)
    e = tl.exp(v)
    y = e / tl.sum(e, axis=0)
    tl.store(y_ptr + row * N + cols, y.to(x_ptr.dtype.element_ty), mask=mask)

def kernel_fn(x, bias):
    orig_shape = x.shape
    B, H, S, N = orig_shape
    x2 = x.contiguous().reshape(-1, N)
    b2 = bias.contiguous().reshape(H, N)
    y = torch.empty_like(x2)
    BLOCK = triton.next_power_of_2(N)
    _scale_bias_softmax_kernel[(x2.shape[0],)](x2, b2, y, H, S, N=N, BLOCK=BLOCK)
    return y.reshape(orig_shape)
""",
    },
    {
        "id": "t18_4d_complex_pair_mul",
        "signature": "def kernel_fn(x, a, b):",
        "ref_code": """
import torch
def ref_fn(x, a, b):
    half = x.shape[-1] // 2
    x0, x1 = x[..., :half], x[..., half:]
    y0 = x0 * a - x1 * b
    y1 = x0 * b + x1 * a
    return torch.cat((y0, y1), dim=-1)
""",
        "inputs_code": """
def make_inputs(scale=1.0, b=8, h=8, s=256, d=128):
    torch.manual_seed(202)
    x = torch.randn(b, h, s, d, device="cuda", dtype=torch.bfloat16) * scale
    a = torch.randn(1, 1, s, d // 2, device="cuda", dtype=torch.bfloat16)
    bb = torch.randn(1, 1, s, d // 2, device="cuda", dtype=torch.bfloat16)
    return (x, a, bb)
""",
        "think": "Fuse the paired-half rotation across 4D (B, H, S, D) into a single Triton kernel indexed by row = b*H*S + h*S + s, loading x0/x1 and broadcasted a/b(s, half) once in registers.",
        "cand_code": """
import torch
import triton
import triton.language as tl

@triton.jit
def _pair_rot_kernel(x_ptr, a_ptr, b_ptr, y_ptr, S, HALF: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    s_idx = row % S
    offs = tl.arange(0, BLOCK)
    mask = offs < HALF
    base_x = row * (2 * HALF)
    base_ab = s_idx * HALF
    x0 = tl.load(x_ptr + base_x + offs, mask=mask, other=0.0).to(tl.float32)
    x1 = tl.load(x_ptr + base_x + HALF + offs, mask=mask, other=0.0).to(tl.float32)
    a = tl.load(a_ptr + base_ab + offs, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(b_ptr + base_ab + offs, mask=mask, other=0.0).to(tl.float32)
    y0 = x0 * a - x1 * b
    y1 = x0 * b + x1 * a
    tl.store(y_ptr + base_x + offs, y0.to(x_ptr.dtype.element_ty), mask=mask)
    tl.store(y_ptr + base_x + HALF + offs, y1.to(x_ptr.dtype.element_ty), mask=mask)

def kernel_fn(x, a, b):
    orig_shape = x.shape
    D = orig_shape[-1]
    HALF = D // 2
    S = orig_shape[-2]
    x2 = x.contiguous().reshape(-1, D)
    a2 = a.contiguous().reshape(S, HALF)
    b2 = b.contiguous().reshape(S, HALF)
    y = torch.empty_like(x2)
    BLOCK = triton.next_power_of_2(HALF)
    _pair_rot_kernel[(x2.shape[0],)](x2, a2, b2, y, S, HALF=HALF, BLOCK=BLOCK)
    return y.reshape(orig_shape)
""",
    },
    {
        "id": "t19_dual_layernorm_pair",
        "signature": "def kernel_fn(a, b, wa, wb, eps=1e-5):",
        "ref_code": """
import torch
def ref_fn(a, b, wa, wb, eps=1e-5):
    af, bf = a.float(), b.float()
    am = af.mean(dim=-1, keepdim=True)
    bm = bf.mean(dim=-1, keepdim=True)
    ao = ((af - am) * torch.rsqrt(((af - am) ** 2).mean(dim=-1, keepdim=True) + eps)).to(a.dtype) * wa
    bo = ((bf - bm) * torch.rsqrt(((bf - bm) ** 2).mean(dim=-1, keepdim=True) + eps)).to(b.dtype) * wb
    return ao, bo
""",
        "inputs_code": """
def make_inputs(scale=1.0, b=8, h=8, s=256, d=128):
    torch.manual_seed(203)
    a = torch.randn(b, h, s, d, device="cuda", dtype=torch.bfloat16) * scale
    bb = torch.randn(b, h, s, d, device="cuda", dtype=torch.bfloat16) * scale
    wa = torch.ones(d, device="cuda", dtype=torch.bfloat16) + 0.1 * torch.randn(d, device="cuda", dtype=torch.bfloat16)
    wb = torch.ones(d, device="cuda", dtype=torch.bfloat16) + 0.1 * torch.randn(d, device="cuda", dtype=torch.bfloat16)
    return (a, bb, wa, wb)
""",
        "think": "Normalize both 4D tensors (a, b) in a single fused Triton kernel flattened via .reshape(-1, D), returning the 2-tuple (ao, bo) reshaped back to their original 4D shapes.",
        "cand_code": """
import torch
import triton
import triton.language as tl

@triton.jit
def _dual_ln_kernel(a_ptr, b_ptr, wa_ptr, wb_ptr, oa_ptr, ob_ptr, eps, D: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < D
    a = tl.load(a_ptr + row * D + cols, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(b_ptr + row * D + cols, mask=mask, other=0.0).to(tl.float32)
    wa = tl.load(wa_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    wb = tl.load(wb_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    am = tl.sum(a, axis=0) / D
    bm = tl.sum(b, axis=0) / D
    da = tl.where(mask, a - am, 0.0)
    db = tl.where(mask, b - bm, 0.0)
    oa = da * tl.rsqrt(tl.sum(da * da, axis=0) / D + eps) * wa
    ob = db * tl.rsqrt(tl.sum(db * db, axis=0) / D + eps) * wb
    tl.store(oa_ptr + row * D + cols, oa.to(a_ptr.dtype.element_ty), mask=mask)
    tl.store(ob_ptr + row * D + cols, ob.to(b_ptr.dtype.element_ty), mask=mask)

def kernel_fn(a, b, wa, wb, eps=1e-5):
    sa, sb = a.shape, b.shape
    D = sa[-1]
    a2 = a.contiguous().reshape(-1, D)
    b2 = b.contiguous().reshape(-1, D)
    oa = torch.empty_like(a2)
    ob = torch.empty_like(b2)
    BLOCK = triton.next_power_of_2(D)
    _dual_ln_kernel[(a2.shape[0],)](a2, b2, wa.contiguous(), wb.contiguous(), oa, ob, eps, D=D, BLOCK=BLOCK)
    return oa.reshape(sa), ob.reshape(sb)
""",
    },
    {
        "id": "t20_3d_linear_tanh_scale",
        "signature": "def kernel_fn(x, w, alpha=10.0):",
        "ref_code": """
import torch, torch.nn.functional as F
def ref_fn(x, w, alpha=10.0):
    y = F.linear(x, w)
    return alpha * torch.tanh(y / alpha)
""",
        "inputs_code": """
def make_inputs(scale=1.0, b=8, s=256, d=1024, h=2048):
    torch.manual_seed(204)
    x = torch.randn(b, s, d, device="cuda", dtype=torch.bfloat16) * scale
    w = torch.randn(h, d, device="cuda", dtype=torch.bfloat16) * 0.02
    return (x, w)
""",
        "think": "Use cuBLAS F.linear(x, w) for the GEMM (preserving 3D shape (B, S, H)), then fuse divide + tanh + multiply in a single 1D Triton elementwise kernel.",
        "cand_code": """
import torch
import torch.nn.functional as F
import triton
import triton.language as tl

@triton.jit
def _softcap_kernel(y_ptr, out_ptr, alpha, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    y = tl.load(y_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    z = y / alpha
    e2 = tl.exp(2.0 * tl.minimum(tl.maximum(z, -20.0), 20.0))
    t = (e2 - 1.0) / (e2 + 1.0)
    out = alpha * t
    tl.store(out_ptr + offs, out.to(y_ptr.dtype.element_ty), mask=mask)

def kernel_fn(x, w, alpha=10.0):
    y = F.linear(x, w).contiguous()
    out = torch.empty_like(y)
    n = y.numel()
    BLOCK = 1024
    _softcap_kernel[(triton.cdiv(n, BLOCK),)](y, out, float(alpha), n, BLOCK=BLOCK)
    return out
""",
    },
    {
        "id": "t21_3d_residual_sigmoid_interp",
        "signature": "def kernel_fn(a, b, gate_logits):",
        "ref_code": """
import torch
def ref_fn(a, b, gate_logits):
    g = torch.sigmoid(gate_logits.float()).to(a.dtype)
    return a + g * (b - a)
""",
        "inputs_code": """
def make_inputs(scale=1.0, b=16, s=256, d=2048):
    torch.manual_seed(205)
    a = torch.randn(b, s, d, device="cuda", dtype=torch.bfloat16) * scale
    bb = torch.randn(b, s, d, device="cuda", dtype=torch.bfloat16) * scale
    gl = torch.randn(b, s, d, device="cuda", dtype=torch.bfloat16)
    return (a, bb, gl)
""",
        "think": "Fuse sigmoid + linear interpolation over arbitrary N-D tensors in a single 1D flat Triton kernel using a.numel(), avoiding intermediate allocations and preserving exact output shape.",
        "cand_code": """
import torch
import triton
import triton.language as tl

@triton.jit
def _interp_kernel(a_ptr, b_ptr, g_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    a = tl.load(a_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(b_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    gl = tl.load(g_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    g = tl.sigmoid(gl)
    out = a + g * (b - a)
    tl.store(out_ptr + offs, out.to(a_ptr.dtype.element_ty), mask=mask)

def kernel_fn(a, b, gate_logits):
    a_c = a.contiguous()
    b_c = b.contiguous()
    g_c = gate_logits.contiguous()
    out = torch.empty_like(a_c)
    n = a_c.numel()
    BLOCK = 1024
    _interp_kernel[(triton.cdiv(n, BLOCK),)](a_c, b_c, g_c, out, n, BLOCK=BLOCK)
    return out
""",
    },
    {
        "id": "t22_fused_top4_gate_norm",
        "signature": "def kernel_fn(logits):",
        "ref_code": """
import torch, torch.nn.functional as F
def ref_fn(logits):
    probs = F.softmax(logits.float(), dim=-1)
    vals, idx = torch.topk(probs, k=4, dim=-1)
    vals = vals / vals.sum(dim=-1, keepdim=True)
    return vals.to(logits.dtype), idx
""",
        "inputs_code": """
def make_inputs(scale=1.0, n=8192, e=64):
    torch.manual_seed(206)
    logits = torch.randn(n, e, device="cuda", dtype=torch.bfloat16) * scale
    return (logits,)
""",
        "think": "For top-4 routing over E=64 experts, topk(logits, k=4) gives the exact same indices and normalized softmax weights as topk(softmax(logits), k=4) because exp is monotonic, so we can fuse top-4 + softmax normalization in a single Triton kernel or topk-on-logits + fused 4-element softmax!",
        "cand_code": """
import torch
import triton
import triton.language as tl

@triton.jit
def _norm4_softmax_kernel(v_ptr, out_ptr, n_rows, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    row = pid * BLOCK + tl.arange(0, BLOCK)
    mask = row < n_rows
    base = row * 4
    v0 = tl.load(v_ptr + base + 0, mask=mask, other=0.0).to(tl.float32)
    v1 = tl.load(v_ptr + base + 1, mask=mask, other=0.0).to(tl.float32)
    v2 = tl.load(v_ptr + base + 2, mask=mask, other=0.0).to(tl.float32)
    v3 = tl.load(v_ptr + base + 3, mask=mask, other=0.0).to(tl.float32)
    m = tl.maximum(tl.maximum(v0, v1), tl.maximum(v2, v3))
    e0, e1, e2, e3 = tl.exp(v0 - m), tl.exp(v1 - m), tl.exp(v2 - m), tl.exp(v3 - m)
    inv = 1.0 / (e0 + e1 + e2 + e3)
    dt = out_ptr.dtype.element_ty
    tl.store(out_ptr + base + 0, (e0 * inv).to(dt), mask=mask)
    tl.store(out_ptr + base + 1, (e1 * inv).to(dt), mask=mask)
    tl.store(out_ptr + base + 2, (e2 * inv).to(dt), mask=mask)
    tl.store(out_ptr + base + 3, (e3 * inv).to(dt), mask=mask)

def kernel_fn(logits):
    vals, idx = torch.topk(logits, k=4, dim=-1)
    vals_c = vals.contiguous()
    out = torch.empty_like(vals_c)
    n_rows = vals_c.shape[0]
    BLOCK = 256
    _norm4_softmax_kernel[(triton.cdiv(n_rows, BLOCK),)](vals_c, out, n_rows, BLOCK=BLOCK)
    return out, idx
""",
    },
    {
        "id": "t23_3d_dual_linear_gelu_mul",
        "signature": "def kernel_fn(x, w1, w2):",
        "ref_code": """
import torch, torch.nn.functional as F
def ref_fn(x, w1, w2):
    return F.gelu(F.linear(x, w1)) * F.linear(x, w2)
""",
        "inputs_code": """
def make_inputs(scale=1.0, b=8, s=256, d=1024, h=2048):
    torch.manual_seed(207)
    x = torch.randn(b, s, d, device="cuda", dtype=torch.bfloat16) * scale
    w1 = torch.randn(h, d, device="cuda", dtype=torch.bfloat16) * 0.02
    w2 = torch.randn(h, d, device="cuda", dtype=torch.bfloat16) * 0.02
    return (x, w1, w2)
""",
        "think": "Concatenate [w1; w2] into a single cuBLAS GEMM F.linear(x, w12) yielding shape (*, 2*H), then fuse exact erf-based gelu(a) * b in a Triton kernel producing (*, H).",
        "cand_code": """
import torch
import torch.nn.functional as F
import triton
import triton.language as tl

@triton.jit
def _fused_gelu_mul_split_kernel(ab_ptr, out_ptr, H: tl.constexpr, n_rows, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col_blk = tl.program_id(1)
    cols = col_blk * BLOCK + tl.arange(0, BLOCK)
    mask = cols < H
    a = tl.load(ab_ptr + row * (2 * H) + cols, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(ab_ptr + row * (2 * H) + H + cols, mask=mask, other=0.0).to(tl.float32)
    g = 0.5 * a * (1.0 + tl.erf(a * 0.7071067811865476))
    out = g * b
    tl.store(out_ptr + row * H + cols, out.to(out_ptr.dtype.element_ty), mask=mask)

def kernel_fn(x, w1, w2):
    H = w1.shape[0]
    w12 = torch.cat((w1, w2), dim=0)
    ab = F.linear(x, w12).contiguous()
    out_shape = ab.shape[:-1] + (H,)
    ab2 = ab.reshape(-1, 2 * H)
    out = torch.empty((ab2.shape[0], H), device=x.device, dtype=x.dtype)
    BLOCK = 512
    grid = (ab2.shape[0], triton.cdiv(H, BLOCK))
    _fused_gelu_mul_split_kernel[grid](ab2, out, H=H, n_rows=ab2.shape[0], BLOCK=BLOCK)
    return out.reshape(out_shape)
""",
    },
    {
        "id": "t24_3d_linear_silu_linear",
        "signature": "def kernel_fn(x, w1, w2):",
        "ref_code": """
import torch, torch.nn.functional as F
def ref_fn(x, w1, w2):
    h = F.silu(F.linear(x, w1))
    return F.linear(h, w2)
""",
        "inputs_code": """
def make_inputs(scale=1.0, b=8, s=256, d=1024, h=2048):
    torch.manual_seed(208)
    x = torch.randn(b, s, d, device="cuda", dtype=torch.bfloat16) * scale
    w1 = torch.randn(h, d, device="cuda", dtype=torch.bfloat16) * 0.02
    w2 = torch.randn(d, h, device="cuda", dtype=torch.bfloat16) * 0.02
    return (x, w1, w2)
""",
        "think": "Run the first cuBLAS GEMM F.linear(x, w1), apply in-place Triton SiLU kernel on the flat tensor, then run F.linear(h, w2).",
        "cand_code": """
import torch
import torch.nn.functional as F
import triton
import triton.language as tl

@triton.jit
def _silu_inplace_kernel(x_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    y = x * tl.sigmoid(x)
    tl.store(x_ptr + offs, y.to(x_ptr.dtype.element_ty), mask=mask)

def kernel_fn(x, w1, w2):
    h = F.linear(x, w1).contiguous()
    n = h.numel()
    BLOCK = 1024
    _silu_inplace_kernel[(triton.cdiv(n, BLOCK),)](h, n, BLOCK=BLOCK)
    return F.linear(h, w2)
""",
    },
    {
        "id": "t25_4d_masked_row_softmax",
        "signature": "def kernel_fn(x, mask):",
        "ref_code": """
import torch, torch.nn.functional as F
def ref_fn(x, mask):
    xf = x.float().masked_fill(~mask, float("-inf"))
    return F.softmax(xf, dim=-1).to(x.dtype)
""",
        "inputs_code": """
def make_inputs(scale=1.0, b=4, h=8, s=256):
    torch.manual_seed(209)
    x = torch.randn(b, h, s, s, device="cuda", dtype=torch.bfloat16) * scale
    m = torch.tril(torch.ones(s, s, device="cuda", dtype=torch.bool))
    return (x, m)
""",
        "think": "Flatten 4D (B, H, S, S) to (-1, S), map row_idx % S to the 2D boolean mask row, and fuse masked_fill + stable row softmax in one Triton kernel.",
        "cand_code": """
import torch
import triton
import triton.language as tl

@triton.jit
def _masked_softmax_kernel(x_ptr, m_ptr, y_ptr, S, N: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    s_idx = row % S
    cols = tl.arange(0, BLOCK)
    in_bounds = cols < N
    m = tl.load(m_ptr + s_idx * N + cols, mask=in_bounds, other=0) != 0
    x = tl.load(x_ptr + row * N + cols, mask=in_bounds, other=0.0).to(tl.float32)
    v = tl.where(in_bounds & m, x, -float("inf"))
    v = v - tl.max(v, axis=0)
    e = tl.exp(v)
    y = e / tl.sum(e, axis=0)
    tl.store(y_ptr + row * N + cols, y.to(x_ptr.dtype.element_ty), mask=in_bounds)

def kernel_fn(x, mask):
    orig_shape = x.shape
    S, N = orig_shape[-2], orig_shape[-1]
    x2 = x.contiguous().reshape(-1, N)
    m2 = mask.contiguous().reshape(S, N)
    y = torch.empty_like(x2)
    BLOCK = triton.next_power_of_2(N)
    _masked_softmax_kernel[(x2.shape[0],)](x2, m2, y, S, N=N, BLOCK=BLOCK)
    return y.reshape(orig_shape)
""",
    },
    {
        "id": "t26_dual_rmsnorm_scale_pair",
        "signature": "def kernel_fn(a, b, wa, wb, scale=1.0, eps=1e-6):",
        "ref_code": """
import torch
def ref_fn(a, b, wa, wb, scale=1.0, eps=1e-6):
    af, bf = a.float(), b.float()
    ao = (af * torch.rsqrt(af.pow(2).mean(dim=-1, keepdim=True) + eps)).to(a.dtype) * wa * scale
    bo = (bf * torch.rsqrt(bf.pow(2).mean(dim=-1, keepdim=True) + eps)).to(b.dtype) * wb * scale
    return ao, bo
""",
        "inputs_code": """
def make_inputs(scale=1.0, b=8, h=8, s=256, d=128):
    torch.manual_seed(210)
    a = torch.randn(b, h, s, d, device="cuda", dtype=torch.bfloat16) * scale
    bb = torch.randn(b, h, s, d, device="cuda", dtype=torch.bfloat16) * scale
    wa = torch.ones(d, device="cuda", dtype=torch.bfloat16) + 0.1 * torch.randn(d, device="cuda", dtype=torch.bfloat16)
    wb = torch.ones(d, device="cuda", dtype=torch.bfloat16) + 0.1 * torch.randn(d, device="cuda", dtype=torch.bfloat16)
    return (a, bb, wa, wb, 0.25)
""",
        "think": "Fuse dual RMSNorm + weight + scalar multiply across arbitrary N-D (a, b) via .reshape(-1, D) in one Triton kernel and return both reshaped tensors.",
        "cand_code": """
import torch
import triton
import triton.language as tl

@triton.jit
def _dual_rms_scale_kernel(a_ptr, b_ptr, wa_ptr, wb_ptr, oa_ptr, ob_ptr, scale, eps, D: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < D
    a = tl.load(a_ptr + row * D + cols, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(b_ptr + row * D + cols, mask=mask, other=0.0).to(tl.float32)
    wa = tl.load(wa_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    wb = tl.load(wb_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    oa = a * tl.rsqrt(tl.sum(a * a, axis=0) / D + eps) * wa * scale
    ob = b * tl.rsqrt(tl.sum(b * b, axis=0) / D + eps) * wb * scale
    tl.store(oa_ptr + row * D + cols, oa.to(a_ptr.dtype.element_ty), mask=mask)
    tl.store(ob_ptr + row * D + cols, ob.to(b_ptr.dtype.element_ty), mask=mask)

def kernel_fn(a, b, wa, wb, scale=1.0, eps=1e-6):
    sa, sb = a.shape, b.shape
    D = sa[-1]
    a2 = a.contiguous().reshape(-1, D)
    b2 = b.contiguous().reshape(-1, D)
    oa = torch.empty_like(a2)
    ob = torch.empty_like(b2)
    BLOCK = triton.next_power_of_2(D)
    _dual_rms_scale_kernel[(a2.shape[0],)](a2, b2, wa.contiguous(), wb.contiguous(), oa, ob, float(scale), float(eps), D=D, BLOCK=BLOCK)
    return oa.reshape(sa), ob.reshape(sb)
""",
    },
    {
        "id": "t27_3d_lowrank_gate_blend",
        "signature": "def kernel_fn(x, y, w_down, w_up):",
        "ref_code": """
import torch, torch.nn.functional as F
def ref_fn(x, y, w_down, w_up):
    g = torch.sigmoid(F.linear(F.linear(x, w_down), w_up).float()).to(x.dtype)
    return x + g * (y - x)
""",
        "inputs_code": """
def make_inputs(scale=1.0, b=8, s=256, d=1024, r=64):
    torch.manual_seed(211)
    x = torch.randn(b, s, d, device="cuda", dtype=torch.bfloat16) * scale
    y = torch.randn(b, s, d, device="cuda", dtype=torch.bfloat16) * scale
    wd = torch.randn(r, d, device="cuda", dtype=torch.bfloat16) * 0.05
    wu = torch.randn(d, r, device="cuda", dtype=torch.bfloat16) * 0.05
    return (x, y, wd, wu)
""",
        "think": "Compute the low-rank gate logits with two tiny cuBLAS F.linear calls, then fuse sigmoid + residual blend in a single 1D Triton elementwise kernel preserving 3D shape.",
        "cand_code": """
import torch
import torch.nn.functional as F
import triton
import triton.language as tl

@triton.jit
def _blend_kernel(x_ptr, y_ptr, g_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    y = tl.load(y_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    gl = tl.load(g_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    g = tl.sigmoid(gl)
    out = x + g * (y - x)
    tl.store(out_ptr + offs, out.to(x_ptr.dtype.element_ty), mask=mask)

def kernel_fn(x, y, w_down, w_up):
    gl = F.linear(F.linear(x, w_down), w_up).contiguous()
    x_c = x.contiguous()
    y_c = y.contiguous()
    out = torch.empty_like(x_c)
    n = x_c.numel()
    BLOCK = 1024
    _blend_kernel[(triton.cdiv(n, BLOCK),)](x_c, y_c, gl, out, n, BLOCK=BLOCK)
    return out
""",
    },
    {
        "id": "t28_3d_linear_relu_sq_linear",
        "signature": "def kernel_fn(x, w1, w2):",
        "ref_code": """
import torch, torch.nn.functional as F
def ref_fn(x, w1, w2):
    h = F.relu(F.linear(x, w1)).pow(2)
    return F.linear(h, w2)
""",
        "inputs_code": """
def make_inputs(scale=1.0, b=8, s=256, d=1024, h=2048):
    torch.manual_seed(212)
    x = torch.randn(b, s, d, device="cuda", dtype=torch.bfloat16) * scale
    w1 = torch.randn(h, d, device="cuda", dtype=torch.bfloat16) * 0.02
    w2 = torch.randn(d, h, device="cuda", dtype=torch.bfloat16) * 0.02
    return (x, w1, w2)
""",
        "think": "Run F.linear(x, w1), apply in-place Triton fused relu^2 activation over the flat tensor, then run F.linear(h, w2).",
        "cand_code": """
import torch
import torch.nn.functional as F
import triton
import triton.language as tl

@triton.jit
def _relu_sq_inplace_kernel(x_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    r = tl.maximum(x, 0.0)
    tl.store(x_ptr + offs, (r * r).to(x_ptr.dtype.element_ty), mask=mask)

def kernel_fn(x, w1, w2):
    h = F.linear(x, w1).contiguous()
    n = h.numel()
    BLOCK = 1024
    _relu_sq_inplace_kernel[(triton.cdiv(n, BLOCK),)](h, n, BLOCK=BLOCK)
    return F.linear(h, w2)
""",
    },
]


@app.function(image=image, gpu="H200", timeout=900, volumes={"/vol": hf_vol})
def build_sft_v2_dataset():
    sys.path.insert(0, "/root")
    import prep_mod
    from datasets import load_dataset

    all_specs = list(prep_mod.TRAIN_KERNEL_SPECS) + NEW_TRAIN_SPECS
    eval_ids = {c["id"] for c in prep_mod.EVAL_CHALLENGES}
    assert len({s["id"] for s in all_specs} & eval_ids) == 0, "Train/eval ID overlap!"

    print(f"=== Verifying {len(all_specs)} disjoint training kernels on H200 ===")
    verified = []
    for spec in all_specs:
        res = prep_mod._grade_kernel_subprocess(spec["ref_code"], spec["inputs_code"], [1.0, 10.0], spec["cand_code"])
        ok = bool(res.get("correct"))
        sp = float(res.get("speedup", 0.0))
        print(f"  [Verify] {spec['id']:38s} ok={str(ok):5s} sp={sp:6.2f}x err={res.get('error', '')[:70]}")
        if ok and sp >= 1.0:
            verified.append((spec, sp))

    print(f"\nVerified {len(verified)}/{len(all_specs)} kernels (mean speedup: {sum(s for _, s in verified)/max(1, len(verified)):.2f}x)")

    prompt_templates = [
        (
            "Write a faster GPU implementation of the reference PyTorch function below for NVIDIA H200 (CUDA/Triton or fused PyTorch).\n"
            "Your function MUST have the exact signature `{sig}` and match the reference numerically across both normal and large-magnitude inputs.\n"
            "Return ONLY a single ```python ... ``` code block containing all necessary imports and `kernel_fn`.\n\n"
            "Reference:\n```python\n{ref}\n```"
        ),
        (
            "Optimize this PyTorch reference into a high-throughput Triton/CUDA GPU kernel on H200.\n"
            "Requirements: exact signature `{sig}`, numerically accurate at normal and 10x input scales, single ```python ... ``` block.\n\n"
            "```python\n{ref}\n```"
        ),
        (
            "Fuse and accelerate the following PyTorch operation for NVIDIA Hopper (H200) GPUs using Triton.\n"
            "Keep the exact function signature `{sig}` and output ONLY one ```python ... ``` code block.\n\n"
            "```python\n{ref}\n```"
        ),
    ]

    rows = []
    for spec, sp in verified:
        ref_clean = spec["ref_code"].strip()
        cand_clean = spec["cand_code"].strip()
        assistant = f"<think>\n{spec['think']}\n</think>\n\n```python\n{cand_clean}\n```"
        for tpl in prompt_templates:
            rows.append(
                {
                    "messages": [
                        {"role": "user", "content": tpl.format(sig=spec["signature"], ref=ref_clean)},
                        {"role": "assistant", "content": assistant},
                    ]
                }
            )

    # Replay from TRAIN splits ONLY (zero test overlap): 32 GSM8K + 12 MBPP
    gsm_tr = load_dataset("openai/gsm8k", "main", split="train").select(range(32))
    for r in gsm_tr:
        rows.append(
            {
                "messages": [
                    {"role": "user", "content": f"{r['question']}\nSolve step by step and end with `#### <answer>`."},
                    {"role": "assistant", "content": r["answer"]},
                ]
            }
        )

    mbpp_tr = load_dataset("google-research-datasets/mbpp", "sanitized", split="train").select(range(12))
    for r in mbpp_tr:
        rows.append(
            {
                "messages": [
                    {
                        "role": "user",
                        "content": (
                            f"Write a Python function to solve the task below so it passes the assertions.\n"
                            f"Task: {r['prompt']}\nExample test: {r['test_list'][0]}\n"
                            "Return ONLY a single ```python ... ``` code block."
                        ),
                    },
                    {"role": "assistant", "content": f"```python\n{r['code'].strip()}\n```"},
                ]
            }
        )

    out_path = Path("/vol/phase2_data/kernel_sft_v2_train.jsonl")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    jsonl_str = "\n".join(json.dumps(r) for r in rows) + "\n"
    out_path.write_text(jsonl_str)
    hf_vol.commit()
    print(f"Exported {len(rows)} SFT-v2 rows ({len(verified)*3} kernel + 32 GSM8K + 12 MBPP) to {out_path}")
    return {"n_verified": len(verified), "n_total_specs": len(all_specs), "n_rows": len(rows), "jsonl": jsonl_str}


@app.local_entrypoint()
def main():
    res = build_sft_v2_dataset.remote()
    Path("/tmp/kernel_sft_v2_train.jsonl").write_text(res["jsonl"])
    print(f"Saved /tmp/kernel_sft_v2_train.jsonl ({res['n_rows']} rows, {res['n_verified']}/{res['n_total_specs']} verified kernels)")
