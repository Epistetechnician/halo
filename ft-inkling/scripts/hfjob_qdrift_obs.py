"""Observational Procrustes / Q-drift diagnostic for one Inkling RLVR round.

Compares the already-completed continual-training transition v2 -> v3 without
training anything.  It replays the exact GSM8K+MBPP replay bank used to build
NullSpaceEchelon's Q, measures replay KL, fits paired orthogonal Procrustes
maps at every hooked LoRA linear input, and scores post-round activation
energy captured by frozen Q0, rotated Q0, and recomputed Q1.

Writes /outputs/qdrift_inkling_v2_v3.json.
"""

from __future__ import annotations

import json
import math
import os
import re
import time
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoTokenizer

MODEL_ID = "thinkingmachines/Inkling-2-Mini"
ADAPTER_PRE = os.environ.get("ADAPTER_PRE", "/outputs/inkling2-kernel-rlvr-v2")
ADAPTER_POST = os.environ.get("ADAPTER_POST", "/outputs/inkling2-kernel-rlvr-v3")
OUT_PATH = Path(os.environ.get("QDRIFT_OUT", "/outputs/qdrift_inkling_v2_v3.json"))
MAX_RANK = 64
ENERGY_THRESHOLD = 0.999
MAX_LEN = 512
BATCH_SIZE = 2


def build_replay_batches(tokenizer):
    gsm_tr = load_dataset("openai/gsm8k", "main", split="train").select(range(24))
    mbpp_tr = load_dataset("google-research-datasets/mbpp", "sanitized", split="train").select(range(8))
    replay_texts = [
        tokenizer.apply_chat_template(
            [
                {"role": "user", "content": f"{r['question']}\nSolve step by step and end with `#### <answer>`."},
                {"role": "assistant", "content": r["answer"]},
            ],
            tokenize=False,
        )
        for r in gsm_tr
    ] + [
        tokenizer.apply_chat_template(
            [
                {"role": "user", "content": f"Write a Python function: {r['prompt']}"},
                {"role": "assistant", "content": f"```python\n{r['code']}\n```"},
            ],
            tokenize=False,
        )
        for r in mbpp_tr
    ]
    batches = []
    for i in range(0, len(replay_texts), BATCH_SIZE):
        enc = tokenizer(
            replay_texts[i : i + BATCH_SIZE],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=MAX_LEN,
        )
        batches.append({"input_ids": enc["input_ids"].cuda(), "attention_mask": enc["attention_mask"].cuda()})
    return batches, len(replay_texts)


def trainable_linear_items(model):
    items = []
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear) and module.weight.requires_grad:
            items.append((name, module))
    return items


def capture_pre_batch(model, batch):
    store = defaultdict(list)
    handles = []

    def make_hook(key):
        def hook(_mod, inputs):
            if inputs and isinstance(inputs[0], torch.Tensor):
                store[key].append(inputs[0].detach().clone())
        return hook

    for name, module in trainable_linear_items(model):
        handles.append(module.register_forward_pre_hook(make_hook(f"{name}.weight")))
    try:
        with torch.no_grad():
            out = model(**batch, use_cache=False)
    finally:
        for h in handles:
            h.remove()
    logits = out.logits if hasattr(out, "logits") else out[0]
    return store, logits


def accumulate_post_batch(model, batch, pre_store, stats):
    counts = defaultdict(int)
    handles = []
    errors = []

    def make_hook(key):
        def hook(_mod, inputs):
            if not inputs or not isinstance(inputs[0], torch.Tensor):
                return
            idx = counts[key]
            counts[key] += 1
            if key not in pre_store or idx >= len(pre_store[key]):
                errors.append(f"missing paired pre activation for {key} invocation {idx}")
                return
            x0 = pre_store[key][idx].reshape(-1, pre_store[key][idx].shape[-1]).float()
            x1 = inputs[0].detach().reshape(-1, inputs[0].shape[-1]).float()
            if x0.shape != x1.shape:
                errors.append(f"shape mismatch for {key} invocation {idx}: {tuple(x0.shape)} vs {tuple(x1.shape)}")
                return
            st = stats[key]
            d = x0.shape[1]
            if "gram0" not in st:
                st["gram0"] = torch.zeros(d, d, device=x0.device, dtype=torch.float32)
                st["gram1"] = torch.zeros(d, d, device=x0.device, dtype=torch.float32)
                st["cross"] = torch.zeros(d, d, device=x0.device, dtype=torch.float32)
            st["rows"] += int(x0.shape[0])
            st["passes"] += 1
            xt0 = x0.transpose(0, 1)
            st["gram0"].addmm_(xt0, x0)
            st["gram1"].addmm_(x1.transpose(0, 1), x1)
            st["cross"].addmm_(xt0, x1)
        return hook

    for name, module in trainable_linear_items(model):
        handles.append(module.register_forward_pre_hook(make_hook(f"{name}.weight")))
    try:
        with torch.no_grad():
            out = model(**batch, use_cache=False)
    finally:
        for h in handles:
            h.remove()
    logits = out.logits if hasattr(out, "logits") else out[0]
    return logits, counts, errors


@torch.no_grad()
def kl_metrics_for_batch(logits_pre, logits_post, input_ids, attention_mask):
    """Tokenwise forward and reverse KL for next-token predictions on valid positions."""
    lp_positions = logits_pre[:, :-1, :].reshape(-1, logits_pre.shape[-1])
    lt_positions = logits_post[:, :-1, :].reshape(-1, logits_post.shape[-1])
    targets = input_ids[:, 1:].reshape(-1)
    valid = (attention_mask[:, 1:].reshape(-1) > 0).nonzero(as_tuple=False).flatten()
    sums = {
        "kl_pre_to_post": 0.0,
        "kl_post_to_pre": 0.0,
        "nll_pre": 0.0,
        "nll_post": 0.0,
        "max_kl_pre_to_post": 0.0,
        "count": 0,
    }
    for chunk in valid.split(256):
        z0 = lp_positions[chunk].float()
        z1 = lt_positions[chunk].float()
        p0 = F.log_softmax(z0, dim=-1)
        p1 = F.log_softmax(z1, dim=-1)
        kl01 = (p0.exp() * (p0 - p1)).sum(dim=-1)
        kl10 = (p1.exp() * (p1 - p0)).sum(dim=-1)
        tgt = targets[chunk]
        sums["kl_pre_to_post"] += float(kl01.sum().item())
        sums["kl_post_to_pre"] += float(kl10.sum().item())
        sums["nll_pre"] += float((-p0.gather(-1, tgt.unsqueeze(-1))).sum().item())
        sums["nll_post"] += float((-p1.gather(-1, tgt.unsqueeze(-1))).sum().item())
        sums["max_kl_pre_to_post"] = max(sums["max_kl_pre_to_post"], float(kl01.max().item()))
        sums["count"] += int(chunk.numel())
    return sums


def basis_from_gram(gram, max_rank=MAX_RANK, energy_threshold=ENERGY_THRESHOLD):
    eigvals, eigvecs = torch.linalg.eigh(gram.double())
    eigvals = eigvals.flip(0).clamp_min(0.0)
    eigvecs = eigvecs.flip(1)
    total = eigvals.sum()
    if float(total.item()) <= 0.0:
        return torch.zeros(gram.shape[0], 0, device=gram.device, dtype=torch.float32), eigvals.float()
    cum = torch.cumsum(eigvals, dim=0) / total
    k_energy = int((cum < energy_threshold).sum().item()) + 1
    k = min(max_rank, k_energy, eigvecs.shape[1])
    return eigvecs[:, :k].float(), eigvals.float()


def capture_energy(gram, q):
    total = torch.trace(gram).item()
    if total <= 0 or q.numel() == 0:
        return 0.0
    return float((torch.trace(q.transpose(0, 1) @ gram @ q) / total).item())


def module_metrics(key, st):
    g0 = st["gram0"]
    g1 = st["gram1"]
    c = st["cross"]
    tr0 = torch.trace(g0).item()
    tr1 = torch.trace(g1).item()
    q0, eig0 = basis_from_gram(g0)
    q1, eig1 = basis_from_gram(g1)

    # Row-space Procrustes: X1 ~= X0 R, where C = X0^T X1 = U S Vh.
    u, s, vh = torch.linalg.svd(c, full_matrices=False)
    r = u @ vh
    rt = r.transpose(0, 1)

    denom = max(tr1, 1e-12)
    raw_resid2 = max(tr0 + tr1 - 2.0 * torch.trace(c).item(), 0.0)
    rot_resid2 = max(tr0 + tr1 - 2.0 * float(s.sum().item()), 0.0)
    q0_post = capture_energy(g1, q0)
    q0r_post = capture_energy(g1, r @ q0) if q0.numel() else 0.0
    q0rt_post = capture_energy(g1, rt @ q0) if q0.numel() else 0.0
    q1_post = capture_energy(g1, q1)

    if q0.numel() and q1.numel():
        ov01 = torch.linalg.svdvals(q0.transpose(0, 1) @ q1)
        overlap01 = float((ov01.pow(2).sum() / min(q0.shape[1], q1.shape[1])).item())
        ovrt = torch.linalg.svdvals((rt @ q0).transpose(0, 1) @ q1)
        overlap_rt_q1 = float((ovrt.pow(2).sum() / min(q0.shape[1], q1.shape[1])).item())
    else:
        overlap01 = 0.0
        overlap_rt_q1 = 0.0

    d = g0.shape[0]
    rot_dev = float((torch.norm(r - torch.eye(d, device=r.device, dtype=r.dtype)) / (2.0 * math.sqrt(d))).item())
    m = re.search(r"layers\.(\d+)\.self_attn\.([^.]+)\.linear\.lora_([AB])", key)
    layer = int(m.group(1)) if m else None
    attn_part = m.group(2) if m else "unknown"
    side = f"lora_{m.group(3)}" if m else "unknown"
    return {
        "key": key,
        "layer": layer,
        "attn_part": attn_part,
        "side": side,
        "dim": d,
        "rows": st["rows"],
        "hook_passes": st["passes"],
        "rank_q0": int(q0.shape[1]),
        "rank_q1": int(q1.shape[1]),
        "trace_pre": tr0,
        "trace_post": tr1,
        "post_pre_energy_ratio": tr1 / max(tr0, 1e-12),
        "raw_relative_change": math.sqrt(raw_resid2 / denom),
        "rotated_relative_residual": math.sqrt(rot_resid2 / denom),
        "rotation_explained_change": max(0.0, math.sqrt(raw_resid2 / denom) - math.sqrt(rot_resid2 / denom)),
        "rotation_frobenius_deviation_unstable": rot_dev,
        "pre_energy_in_q0": capture_energy(g0, q0),
        "pre_energy_in_q1": capture_energy(g0, q1),
        "post_energy_in_q0": q0_post,
        "post_energy_in_Rq0": q0r_post,
        "post_energy_in_RTq0": q0rt_post,
        "post_energy_in_q1": q1_post,
        "protected_rotation_deviation": float((torch.norm((rt - torch.eye(d, device=rt.device, dtype=rt.dtype)) @ q0) / (2.0 * math.sqrt(max(1, q0.shape[1])))).item()) if q0.numel() else 0.0,
        "protected_rotation_mean_cosine": float(torch.trace(q0.transpose(0, 1) @ rt @ q0).item() / max(1, q0.shape[1])) if q0.numel() else 0.0,
        "overlap_q0_q1": min(1.0, overlap01),
        "overlap_RTq0_q1": min(1.0, overlap_rt_q1),
        "top8_eigval_pre_frac": [float(x / max(eig0.sum().item(), 1e-12)) for x in eig0[:8]],
        "top8_eigval_post_frac": [float(x / max(eig1.sum().item(), 1e-12)) for x in eig1[:8]],
    }


def aggregate(records):
    def agg(rows):
        if not rows:
            return {}
        def mean(field):
            return sum(r[field] for r in rows) / len(rows)
        def median(field):
            vals = sorted(r[field] for r in rows)
            return vals[len(vals) // 2] if len(vals) % 2 else 0.5 * (vals[len(vals)//2 - 1] + vals[len(vals)//2])
        energy = sum(max(r["trace_post"], 0.0) for r in rows)
        def wmean(field):
            return sum(r[field] * max(r["trace_post"], 0.0) for r in rows) / max(energy, 1e-12)
        return {
            "count": len(rows),
            "mean_raw_relative_change": mean("raw_relative_change"),
            "mean_rotated_relative_residual": mean("rotated_relative_residual"),
            "mean_rotation_frobenius_deviation_unstable": mean("rotation_frobenius_deviation_unstable"),
            "mean_protected_rotation_deviation": mean("protected_rotation_deviation"),
            "mean_protected_rotation_mean_cosine": mean("protected_rotation_mean_cosine"),
            "mean_post_energy_in_q0": mean("post_energy_in_q0"),
            "mean_post_energy_in_RTq0": mean("post_energy_in_RTq0"),
            "mean_post_energy_in_q1": mean("post_energy_in_q1"),
            "median_post_energy_in_q0": median("post_energy_in_q0"),
            "median_post_energy_in_RTq0": median("post_energy_in_RTq0"),
            "median_post_energy_in_q1": median("post_energy_in_q1"),
            "energy_weighted_post_in_q0": wmean("post_energy_in_q0"),
            "energy_weighted_post_in_RTq0": wmean("post_energy_in_RTq0"),
            "energy_weighted_post_in_q1": wmean("post_energy_in_q1"),
            "mean_overlap_q0_q1": mean("overlap_q0_q1"),
            "mean_overlap_RTq0_q1": mean("overlap_RTq0_q1"),
        }

    return {
        "all": agg(records),
        "lora_A": agg([r for r in records if r["side"] == "lora_A"]),
        "lora_B": agg([r for r in records if r["side"] == "lora_B"]),
        "looped_layers_6_17_lora_A": agg([r for r in records if r["side"] == "lora_A" and r["layer"] is not None and 6 <= r["layer"] <= 17]),
        "unlooped_layers_lora_A": agg([r for r in records if r["side"] == "lora_A" and r["layer"] is not None and not (6 <= r["layer"] <= 17)]),
    }


def main():
    t0 = time.perf_counter()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    assert Path(ADAPTER_PRE).is_dir(), f"missing {ADAPTER_PRE}"
    assert Path(ADAPTER_POST).is_dir(), f"missing {ADAPTER_POST}"

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = "<|endoftext|>"
    tokenizer.padding_side = "left"
    batches, n_texts = build_replay_batches(tokenizer)
    print(f"Prepared {n_texts} replay texts in {len(batches)} batches", flush=True)  # noqa: T201

    def load_adapter(path):
        base = AutoModelForImageTextToText.from_pretrained(
            MODEL_ID,
            dtype=torch.bfloat16,
            device_map="cuda",
            trust_remote_code=True,
        )
        model = PeftModel.from_pretrained(base, path, is_trainable=True)
        model.eval()
        return model

    print("Loading pre-round v2 adapter", flush=True)  # noqa: T201
    pre = load_adapter(ADAPTER_PRE)
    print("Loading post-round v3 adapter", flush=True)  # noqa: T201
    post = load_adapter(ADAPTER_POST)
    n_hooks_pre = len(trainable_linear_items(pre))
    n_hooks_post = len(trainable_linear_items(post))
    print(f"hooked trainable Linear modules: pre={n_hooks_pre}, post={n_hooks_post}", flush=True)  # noqa: T201
    assert n_hooks_pre == n_hooks_post == 240

    stats = defaultdict(lambda: {"rows": 0, "passes": 0})
    kl_totals = defaultdict(float)
    hook_errors = []
    batch_rows = []
    for bi, batch in enumerate(batches):
        tb = time.perf_counter()
        pre_store, logits_pre = capture_pre_batch(pre, batch)
        logits_post, counts, errors = accumulate_post_batch(post, batch, pre_store, stats)
        hook_errors.extend(errors[:20])
        km = kl_metrics_for_batch(logits_pre, logits_post, batch["input_ids"], batch["attention_mask"])
        for k, v in km.items():
            if k == "max_kl_pre_to_post":
                kl_totals[k] = max(kl_totals[k], float(v))
            else:
                kl_totals[k] += float(v)
        batch_rows.append({"batch": bi, "tokens": km["count"], **{k: (v / max(km["count"], 1) if k.startswith("kl_") or k.startswith("nll_") else v) for k, v in km.items() if k != "count"}})
        del pre_store, logits_pre, logits_post
        torch.cuda.empty_cache()
        print(f"batch {bi+1}/{len(batches)} done in {time.perf_counter()-tb:.1f}s", flush=True)  # noqa: T201

    ntok = max(kl_totals["count"], 1.0)
    replay_kl = {
        "mean_kl_pre_to_post": kl_totals["kl_pre_to_post"] / ntok,
        "mean_kl_post_to_pre": kl_totals["kl_post_to_pre"] / ntok,
        "mean_nll_pre": kl_totals["nll_pre"] / ntok,
        "mean_nll_post": kl_totals["nll_post"] / ntok,
        "mean_nll_delta_post_minus_pre": (kl_totals["nll_post"] - kl_totals["nll_pre"]) / ntok,
        "max_batch_position_kl_pre_to_post": kl_totals["max_kl_pre_to_post"],
        "token_count": int(ntok),
    }

    print("Computing per-module Procrustes and basis metrics", flush=True)  # noqa: T201
    records = []
    for key in sorted(stats):
        if "gram0" not in stats[key]:
            continue
        records.append(module_metrics(key, stats[key]))
        if len(records) % 40 == 0:
            print(f"  metrics for {len(records)} modules", flush=True)  # noqa: T201

    result = {
        "diagnostic": "observational_procrustes_q_drift",
        "model": MODEL_ID,
        "adapter_pre": ADAPTER_PRE,
        "adapter_post": ADAPTER_POST,
        "continual_transition": "inkling2-kernel-rlvr-v2 -> inkling2-kernel-rlvr-v3",
        "replay_bank": "24 GSM8K train + 8 MBPP sanitized train, exact v3 NullSpace capture construction",
        "max_rank": MAX_RANK,
        "energy_threshold": ENERGY_THRESHOLD,
        "max_len": MAX_LEN,
        "batch_size": BATCH_SIZE,
        "hooked_modules": n_hooks_pre,
        "analyzed_modules": len(records),
        "hook_errors": hook_errors[:50],
        "replay_kl": replay_kl,
        "aggregate": aggregate(records),
        "top_raw_drift_lora_A": sorted([r for r in records if r["side"] == "lora_A"], key=lambda r: r["raw_relative_change"], reverse=True)[:15],
        "top_rotation_deviation_unstable_lora_A": sorted([r for r in records if r["side"] == "lora_A"], key=lambda r: r["rotation_frobenius_deviation_unstable"], reverse=True)[:15],
        "largest_frozen_q_protection_gaps_lora_A": sorted([r for r in records if r["side"] == "lora_A"], key=lambda r: r["post_energy_in_q1"] - r["post_energy_in_q0"], reverse=True)[:15],
        "per_module": records,
        "batch_kl": batch_rows,
        "wall_s": round(time.perf_counter() - t0, 1),
    }
    OUT_PATH.write_text(json.dumps(result, indent=2))
    print("Wrote " + str(OUT_PATH), flush=True)  # noqa: T201
    printable = {k: result[k] for k in ["replay_kl", "aggregate", "analyzed_modules", "wall_s"]}
    print("FINAL_QDRIFT_JSON:" + json.dumps(printable), flush=True)  # noqa: T201


if __name__ == "__main__":
    main()
