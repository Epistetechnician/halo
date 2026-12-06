# ruff: noqa
"""HF Jobs (RTX PRO 6000 / H200) Runner:
SFT-v3 Eval + Online Execution-Verified GRPO with NullSpaceEchelon (240/240 looped Q bound!)
+ Post-RLVR Eval on 12 Arena + 8 Fresh Unseen + GSM8K (N=64) + MBPP (N=32).
"""

from __future__ import annotations

import glob
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import types


class _ModalDummy:
    def __init__(self, *a, **kw):
        pass

    def __getattr__(self, name):
        return _ModalDummy()

    def __call__(self, *a, **kw):
        if len(a) == 1 and callable(a[0]) and not kw:
            return a[0]
        return _ModalDummy()


_m = types.ModuleType("modal")
_m.App = _ModalDummy
_m.Image = _ModalDummy()
_m.Volume = _ModalDummy()
sys.modules["modal"] = _m

sys.path.insert(0, "/outputs/scripts")
import nullspace_echelon as nse
import prep_mod
import attack_specs
import sft_v2_mod
import torch
import torch.nn.functional as F
from datasets import load_dataset
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoTokenizer

FRESH_UNSEEN_EVAL = [
    {
        "id": "u01_fused_rmsnorm_gelu",
        "signature": "def kernel_fn(x, w, eps=1e-6):",
        "ref_code": """
import torch, torch.nn.functional as F
def ref_fn(x, w, eps=1e-6):
    xf = x.float()
    n = (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)).to(x.dtype) * w
    return F.gelu(n)
""",
        "inputs_code": """
def make_inputs(scale=1.0, b=16, s=256, d=2048):
    torch.manual_seed(301)
    x = torch.randn(b, s, d, device="cuda", dtype=torch.bfloat16) * scale
    w = torch.ones(d, device="cuda", dtype=torch.bfloat16) + 0.1 * torch.randn(d, device="cuda", dtype=torch.bfloat16)
    return (x, w)
""",
    },
    {
        "id": "u02_4d_scaled_causal_softmax",
        "signature": "def kernel_fn(x, mask, scale=0.125):",
        "ref_code": """
import torch, torch.nn.functional as F
def ref_fn(x, mask, scale=0.125):
    xf = (x.float() * scale).masked_fill(~mask, float("-inf"))
    return F.softmax(xf, dim=-1).to(x.dtype)
""",
        "inputs_code": """
def make_inputs(scale=1.0, b=4, h=8, s=256):
    torch.manual_seed(302)
    x = torch.randn(b, h, s, s, device="cuda", dtype=torch.bfloat16) * scale
    m = torch.tril(torch.ones(s, s, device="cuda", dtype=torch.bool))
    return (x, m, 0.125)
""",
    },
    {
        "id": "u03_dual_rmsnorm_pair",
        "signature": "def kernel_fn(q, k, wq, wk, eps=1e-6):",
        "ref_code": """
import torch
def ref_fn(q, k, wq, wk, eps=1e-6):
    qf, kf = q.float(), k.float()
    qo = (qf * torch.rsqrt(qf.pow(2).mean(dim=-1, keepdim=True) + eps)).to(q.dtype) * wq
    ko = (kf * torch.rsqrt(kf.pow(2).mean(dim=-1, keepdim=True) + eps)).to(k.dtype) * wk
    return qo, ko
""",
        "inputs_code": """
def make_inputs(scale=1.0, b=8, h=8, s=256, d=128):
    torch.manual_seed(303)
    q = torch.randn(b, h, s, d, device="cuda", dtype=torch.bfloat16) * scale
    k = torch.randn(b, h, s, d, device="cuda", dtype=torch.bfloat16) * scale
    wq = torch.ones(d, device="cuda", dtype=torch.bfloat16) + 0.1 * torch.randn(d, device="cuda", dtype=torch.bfloat16)
    wk = torch.ones(d, device="cuda", dtype=torch.bfloat16) + 0.1 * torch.randn(d, device="cuda", dtype=torch.bfloat16)
    return (q, k, wq, wk)
""",
    },
    {
        "id": "u04_fused_bias_silu_mul",
        "signature": "def kernel_fn(a, b, bias):",
        "ref_code": """
import torch, torch.nn.functional as F
def ref_fn(a, b, bias):
    return F.silu(a + bias) * b
""",
        "inputs_code": """
def make_inputs(scale=1.0, b=16, s=256, d=2048):
    torch.manual_seed(304)
    a = torch.randn(b, s, d, device="cuda", dtype=torch.bfloat16) * scale
    bb = torch.randn(b, s, d, device="cuda", dtype=torch.bfloat16) * scale
    bi = torch.randn(d, device="cuda", dtype=torch.bfloat16) * 0.2
    return (a, bb, bi)
""",
    },
    {
        "id": "u05_fused_row_cosine_sim",
        "signature": "def kernel_fn(a, b, eps=1e-6):",
        "ref_code": """
import torch
def ref_fn(a, b, eps=1e-6):
    af, bf = a.float(), b.float()
    num = (af * bf).sum(dim=-1)
    den = torch.sqrt(af.pow(2).sum(dim=-1) + eps) * torch.sqrt(bf.pow(2).sum(dim=-1) + eps)
    return (num / den).to(a.dtype)
""",
        "inputs_code": """
def make_inputs(scale=1.0, n=8192, d=1024):
    torch.manual_seed(305)
    a = torch.randn(n, d, device="cuda", dtype=torch.bfloat16) * scale
    bb = torch.randn(n, d, device="cuda", dtype=torch.bfloat16) * scale
    return (a, bb)
""",
    },
    {
        "id": "u06_fused_softcap_silu",
        "signature": "def kernel_fn(x, cap=8.0):",
        "ref_code": """
import torch, torch.nn.functional as F
def ref_fn(x, cap=8.0):
    xf = x.float()
    c = cap * torch.tanh(xf / cap)
    return F.silu(c).to(x.dtype)
""",
        "inputs_code": """
def make_inputs(scale=1.0, b=16, s=256, d=2048):
    torch.manual_seed(306)
    x = torch.randn(b, s, d, device="cuda", dtype=torch.bfloat16) * scale
    return (x, 8.0)
""",
    },
    {
        "id": "u07_fused_top3_router",
        "signature": "def kernel_fn(logits):",
        "ref_code": """
import torch, torch.nn.functional as F
def ref_fn(logits):
    probs = F.softmax(logits.float(), dim=-1)
    vals, idx = torch.topk(probs, k=3, dim=-1)
    vals = vals / vals.sum(dim=-1, keepdim=True)
    return vals.to(logits.dtype), idx
""",
        "inputs_code": """
def make_inputs(scale=1.0, n=8192, e=64):
    torch.manual_seed(307)
    logits = torch.randn(n, e, device="cuda", dtype=torch.bfloat16) * scale
    return (logits,)
""",
    },
    {
        "id": "u08_fused_residual_layernorm",
        "signature": "def kernel_fn(x, residual, w, b, eps=1e-5):",
        "ref_code": """
import torch
def ref_fn(x, residual, w, b, eps=1e-5):
    h = x.float() + residual.float()
    m = h.mean(dim=-1, keepdim=True)
    v = ((h - m) ** 2).mean(dim=-1, keepdim=True)
    y = ((h - m) * torch.rsqrt(v + eps)).to(x.dtype) * w + b
    return y
""",
        "inputs_code": """
def make_inputs(scale=1.0, b=16, s=256, d=2048):
    torch.manual_seed(308)
    x = torch.randn(b, s, d, device="cuda", dtype=torch.bfloat16) * scale
    r = torch.randn(b, s, d, device="cuda", dtype=torch.bfloat16) * scale
    w = torch.ones(d, device="cuda", dtype=torch.bfloat16) + 0.1 * torch.randn(d, device="cuda", dtype=torch.bfloat16)
    bi = torch.randn(d, device="cuda", dtype=torch.bfloat16) * 0.1
    return (x, r, w, bi)
""",
    },
]


def _compute_reward(res: dict, truncated: bool) -> float:
    if truncated:
        return -0.5
    if not res.get("correct"):
        err = res.get("error", "")
        if "no code" in err.lower() or "missing kernel_fn" in err.lower():
            return -0.25
        return 0.15
    sp = float(res.get("speedup", 1.0))
    return 1.0 + min(2.0, max(0.0, (sp - 1.0) * 0.4))


def _make_prompt(item: dict) -> str:
    return (
        "Write a faster GPU implementation of the reference PyTorch function below for NVIDIA GPU (CUDA/Triton or fused PyTorch).\n"
        f"Your function MUST have the exact signature `{item['signature']}` and match the reference numerically across both normal and large-magnitude inputs.\n"
        "Return ONLY a single ```python ... ``` code block containing all necessary imports and `kernel_fn`.\n\n"
        f"Reference:\n```python\n{item['ref_code'].strip()}\n```"
    )


def _eval_kernel_suite(model, tokenizer, suite: list[dict], tag: str, max_tok: int = 2048):
    model.eval()
    t0 = time.perf_counter()
    results = []
    for item in suite:
        p = tokenizer.apply_chat_template(
            [{"role": "user", "content": _make_prompt(item)}],
            tokenize=False,
            add_generation_prompt=True,
        )
        enc = tokenizer(p, return_tensors="pt").to("cuda")
        with torch.no_grad():
            out = model.generate(
                **enc,
                max_new_tokens=max_tok,
                do_sample=False,
                use_cache=True,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        gen_ids = out[0][enc["input_ids"].shape[1] :]
        n_tok = int(gen_ids.shape[0])
        trunc = n_tok >= max_tok
        text = tokenizer.decode(gen_ids, skip_special_tokens=True)
        cand = prep_mod._extract_code(text)
        res = prep_mod._grade_kernel_subprocess(item["ref_code"], item["inputs_code"], [1.0, 10.0], cand)
        res["id"] = item["id"]
        res["n_tok"] = n_tok
        res["truncated"] = trunc
        results.append(res)
        print(
            f"  [{tag}] {item['id']:32s} tok={n_tok:4d} trunc={str(trunc):5s} "
            f"ok={str(res.get('correct', False)):5s} sp={float(res.get('speedup', 0.0)):5.3f}x err={res.get('error', '')[:65]}",
            flush=True,
        )
    n_ok = sum(1 for r in results if r.get("correct"))
    n_fast = sum(1 for r in results if r.get("correct") and float(r.get("speedup", 0.0)) >= 1.05)
    n_tr = sum(1 for r in results if r["truncated"])
    sps = [float(r.get("speedup", 0.0)) for r in results if r.get("correct")]
    return {
        "total": len(results),
        "truncated": n_tr,
        "correct": n_ok,
        "correct_rate": round(n_ok / len(results), 4),
        "fast_ge_1_05x": n_fast,
        "fast_rate": round(n_fast / len(results), 4),
        "mean_speedup_correct": round(sum(sps) / len(sps), 4) if sps else 0.0,
        "eval_s": round(time.perf_counter() - t0, 1),
        "details": results,
    }


def _eval_gsm8k_mbpp(model, tokenizer):
    model.eval()
    t_g = time.perf_counter()
    gsm = load_dataset("openai/gsm8k", "main", split="test").select(range(64))
    gsm_ok = 0
    for i in range(0, 64, 8):
        batch = [gsm[j] for j in range(i, min(i + 8, 64))]
        prompts = [
            tokenizer.apply_chat_template(
                [{"role": "user", "content": f"{r['question']}\nSolve step by step and end with `#### <answer>`."}],
                tokenize=False,
                add_generation_prompt=True,
            )
            for r in batch
        ]
        enc = tokenizer(prompts, return_tensors="pt", padding=True).to("cuda")
        with torch.no_grad():
            out = model.generate(
                **enc,
                max_new_tokens=384,
                do_sample=False,
                use_cache=True,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        p_len = enc["input_ids"].shape[1]
        for row, seq in zip(batch, out):
            txt = tokenizer.decode(seq[p_len:], skip_special_tokens=True)
            gold = row["answer"].split("####")[-1].strip().replace(",", "")
            m = re.findall(r"####\s*(-?[\d,\.]+)", txt)
            pred = m[-1].replace(",", "").strip() if m else ""
            if not pred:
                nums = re.findall(r"-?\d+(?:\.\d+)?", txt)
                pred = nums[-1] if nums else ""
            if pred == gold:
                gsm_ok += 1
    gsm_s = round(time.perf_counter() - t_g, 1)

    t_m = time.perf_counter()
    mbpp = load_dataset("google-research-datasets/mbpp", "sanitized", split="test").select(range(32))
    mbpp_ok = 0
    for i in range(0, 32, 8):
        batch = [mbpp[j] for j in range(i, min(i + 8, 32))]
        prompts = [
            tokenizer.apply_chat_template(
                [
                    {
                        "role": "user",
                        "content": (
                            f"Write a Python function to solve the task below so it passes the assertions.\n"
                            f"Task: {r['prompt']}\nExample test: {r['test_list'][0]}\n"
                            "Return ONLY a single ```python ... ``` code block."
                        ),
                    }
                ],
                tokenize=False,
                add_generation_prompt=True,
            )
            for r in batch
        ]
        enc = tokenizer(prompts, return_tensors="pt", padding=True).to("cuda")
        with torch.no_grad():
            out = model.generate(
                **enc,
                max_new_tokens=384,
                do_sample=False,
                use_cache=True,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        p_len = enc["input_ids"].shape[1]
        for row, seq in zip(batch, out):
            txt = tokenizer.decode(seq[p_len:], skip_special_tokens=True)
            code = prep_mod._extract_code(txt)
            test_code = code + "\n" + "\n".join(row["test_list"]) + "\n"
            with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
                tf.write(test_code)
                tpath = tf.name
            try:
                p = subprocess.run([sys.executable, tpath], capture_output=True, text=True, timeout=5)
                if p.returncode == 0:
                    mbpp_ok += 1
            except Exception as _e:
                print(f"[warn] {_e}")
    mbpp_s = round(time.perf_counter() - t_m, 1)
    return {
        "gsm8k": {"correct": gsm_ok, "total": 64, "accuracy": round(gsm_ok / 64, 4), "eval_s": gsm_s},
        "mbpp": {"correct": mbpp_ok, "total": 32, "pass_at_1": round(mbpp_ok / 32, 4), "eval_s": mbpp_s},
    }


def replay_nll(model, tokenizer):
    """Teacher-forced mean NLL on the same 32-prompt GSM8K+MBPP replay bank."""
    gsm_tr = load_dataset("openai/gsm8k", "main", split="train").select(range(24))
    mbpp_tr = load_dataset("google-research-datasets/mbpp", "sanitized", split="train").select(range(8))
    texts = [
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
    tot_nll, tot_tok = 0.0, 0
    model.eval()
    with torch.no_grad():
        for i in range(0, len(texts), 4):
            enc = tokenizer(texts[i:i+4], return_tensors="pt", padding=True, truncation=True, max_length=512).to("cuda")
            logits = model(**enc, use_cache=False).logits[:, :-1, :].float()
            tgt = enc["input_ids"][:, 1:]
            mask = enc["attention_mask"][:, 1:] > 0
            lp = F.log_softmax(logits, dim=-1)
            nll = -lp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
            tot_nll += float(nll[mask].sum().item())
            tot_tok += int(mask.sum().item())
    model.train()
    return {"mean_nll": tot_nll / max(tot_tok, 1), "tokens": tot_tok}


def main():
    t_all = time.perf_counter()
    adapter_path = "/outputs/inkling2-kernel-rlvr-v2"
    assert os.path.isdir(adapter_path), "RLVR-v2 adapter missing!"
    print(f"=== Loading thinkingmachines/Inkling-2-Mini + {adapter_path} ===", flush=True)

    model_id = "thinkingmachines/Inkling-2-Mini"
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = "<|endoftext|>"
    tokenizer.padding_side = "left"

    base_model = AutoModelForImageTextToText.from_pretrained(
        model_id,
        dtype=torch.bfloat16,
        device_map="cuda",
        trust_remote_code=True,
    )
    model = PeftModel.from_pretrained(base_model, adapter_path, is_trainable=True)
    model.print_trainable_parameters()

    print("\n=== Capturing 3-pass looped replay basis Q on GSM8K+MBPP train ===", flush=True)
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
    replay_batches = []
    for i in range(0, len(replay_texts), 2):
        enc = tokenizer(replay_texts[i : i + 2], return_tensors="pt", padding=True, truncation=True, max_length=512)
        replay_batches.append({"input_ids": enc["input_ids"].cuda(), "attention_mask": enc["attention_mask"].cuda()})

    t_q = time.perf_counter()
    replay_bases = nse.capture_looped_replay_basis(model, replay_batches, max_rank=int(os.environ.get("QMAXRANK","64")), energy_threshold=0.999)
    print(f"Captured {len(replay_bases)} looped replay bases in {time.perf_counter() - t_q:.1f}s", flush=True)

    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = nse.NullSpaceEchelon(trainable, lr=1.5e-3, weight_decay=0.0, rank=32)

    # Exact match first (replay_bases keys include .weight), then fallback
    norm_bases = {k.replace("base_model.model.", ""): v for k, v in replay_bases.items()}
    param_to_name = {id(p): n for n, p in model.named_parameters() if p.requires_grad}
    bound = 0
    for p in trainable:
        pname = param_to_name[id(p)]
        q_mat = replay_bases.get(pname)
        if q_mat is None:
            q_mat = norm_bases.get(pname.replace("base_model.model.", ""))
        if q_mat is None:
            q_mat = replay_bases.get(pname.rsplit(".", 1)[0])
        if q_mat is None:
            q_mat = norm_bases.get(pname.rsplit(".", 1)[0].replace("base_model.model.", ""))
        if q_mat is not None and p.ndim == 2 and q_mat.shape[0] == p.shape[1]:
            optimizer.set_nullspace_basis(p, q_mat)
            bound += 1
    print(f"Bound {bound}/{len(trainable)} LoRA params to 3-pass looped replay bases", flush=True)
    assert bound == len(trainable), f"Expected {len(trainable)} bound, got {bound}!"

    ref_state = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}

    print("=== Pre-training replay NLL ===", flush=True)
    nll_pre = replay_nll(model, tokenizer)
    print(f"  pre: {nll_pre}", flush=True)

    def seq_logprobs(mdl, input_ids: torch.Tensor, prompt_len: int) -> torch.Tensor:
        logits = mdl(input_ids=input_ids, use_cache=False).logits[:, prompt_len - 1 : -1, :]
        targets = input_ids[:, prompt_len:]
        logp = F.log_softmax(logits.float(), dim=-1)
        return logp.gather(-1, targets.unsqueeze(-1)).squeeze(-1)

    all_train = list(attack_specs.ATTACK_SPECS) + list(reversed(list(sft_v2_mod.NEW_TRAIN_SPECS) + list(prep_mod.TRAIN_KERNEL_SPECS)))
    n_steps = 4
    tasks_per_step = 3
    group_size = 4
    kl_beta = 0.03
    max_gen_tokens = 512
    save_dir = Path("/outputs/inkling2-rankstudy-r" + os.environ.get("QMAXRANK", "64"))
    save_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n=== Starting RLVR-v4 GRPO ({n_steps} steps x {tasks_per_step} tasks x G={group_size}, lr=1.5e-3, NullSpaceEchelon Q={bound}) ===", flush=True)
    rl_history = []
    for step in range(n_steps):
        t_step = time.perf_counter()
        batch_tasks = [all_train[(step * tasks_per_step + j) % len(all_train)] for j in range(tasks_per_step)]

        model.eval()
        all_prompts = []
        for task in batch_tasks:
            p_str = tokenizer.apply_chat_template(
                [{"role": "user", "content": _make_prompt(task)}],
                tokenize=False,
                add_generation_prompt=True,
            )
            all_prompts.extend([p_str] * group_size)

        enc = tokenizer(all_prompts, return_tensors="pt", padding=True).to("cuda")
        prompt_len = enc["input_ids"].shape[1]
        with torch.no_grad():
            gen = model.generate(
                **enc,
                max_new_tokens=max_gen_tokens,
                do_sample=True,
                temperature=0.8,
                top_p=0.95,
                use_cache=True,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )

        rollout_records = []
        for ti, task in enumerate(batch_tasks):
            rewards = []
            group_items = []
            for g in range(group_size):
                seq = gen[ti * group_size + g]
                comp_ids = seq[prompt_len:]
                non_pad = (comp_ids != tokenizer.pad_token_id).nonzero(as_tuple=False)
                comp_len = int(non_pad[-1].item()) + 1 if len(non_pad) > 0 else 1
                seq_trimmed = seq[: prompt_len + comp_len].unsqueeze(0).clone()
                truncated = comp_len >= max_gen_tokens
                text = tokenizer.decode(comp_ids[:comp_len], skip_special_tokens=True)
                cand = prep_mod._extract_code(text)
                res = prep_mod._grade_kernel_subprocess(task["ref_code"], task["inputs_code"], [1.0, 10.0], cand)
                rew = _compute_reward(res, truncated)
                rewards.append(rew)
                group_items.append((seq_trimmed, prompt_len, rew, res))

            mean_r = sum(rewards) / len(rewards)
            std_r = (sum((r - mean_r) ** 2 for r in rewards) / len(rewards)) ** 0.5
            for seq_trimmed, p_len, rew, res in group_items:
                adv = (rew - mean_r) / (std_r + 1e-4) if std_r > 1e-4 else 0.0
                rollout_records.append((task["id"], seq_trimmed, p_len, rew, adv, res))

        model.train()
        optimizer.zero_grad()
        total_loss = 0.0
        n_active = 0
        for task_id, seq_trimmed, p_len, rew, adv, _ in rollout_records:
            if abs(adv) < 1e-4:
                continue
            pol_lp = seq_logprobs(model, seq_trimmed, p_len)
            pg_loss = -(adv * pol_lp.mean())
            (pg_loss / max(1, len(rollout_records))).backward()
            total_loss += float(pg_loss.item())
            n_active += 1

        if n_active > 0:
            l2_anchor = sum((p - ref_state[n]).pow(2).sum() for n, p in model.named_parameters() if p.requires_grad)
            (kl_beta * 0.01 * l2_anchor).backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()

        n_ok = sum(1 for r in rollout_records if r[5].get("correct"))
        mean_rew = sum(r[3] for r in rollout_records) / len(rollout_records)
        sps = [float(r[5].get("speedup", 0.0)) for r in rollout_records if r[5].get("correct")]
        step_log = {
            "step": step + 1,
            "tasks": [t["id"] for t in batch_tasks],
            "correct": n_ok,
            "total": len(rollout_records),
            "mean_reward": round(mean_rew, 4),
            "mean_speedup": round(sum(sps) / len(sps), 3) if sps else 0.0,
            "active_rollouts": n_active,
            "loss": round(total_loss / max(1, n_active), 4),
            "step_s": round(time.perf_counter() - t_step, 1),
        }
        rl_history.append(step_log)
        print(f"  [RLVR-v4 Step {step+1:02d}/{n_steps}] {json.dumps(step_log)}", flush=True)
        model.save_pretrained(str(save_dir))
        tokenizer.save_pretrained(str(save_dir))

    print("\n=== Post-training replay NLL ===", flush=True)
    nll_post = replay_nll(model, tokenizer)
    print(f"  post: {nll_post}", flush=True)
    model.save_pretrained(str(save_dir))
    tokenizer.save_pretrained(str(save_dir))

    summary = {
        "rankstudy": True,
        "qmaxrank": int(os.environ.get("QMAXRANK", "64")),
        "adapter_start": adapter_path,
        "n_steps": n_steps,
        "max_gen_tokens": max_gen_tokens,
        "bound_replay_bases": bound,
        "nll_pre": nll_pre,
        "nll_post": nll_post,
        "replay_nll_delta": round(nll_post["mean_nll"] - nll_pre["mean_nll"], 6),
        "total_wall_s": round(time.perf_counter() - t_all, 1),
        "rl_history": rl_history,
    }
    out_path = Path("/outputs/rankstudy_r" + os.environ.get("QMAXRANK", "64") + ".json")
    out_path.write_text(json.dumps(summary, indent=2))
    print("\nFINAL_RANKSTUDY_JSON:" + json.dumps({k: v for k, v in summary.items() if k != "rl_history"}), flush=True)


if __name__ == "__main__":
    main()
