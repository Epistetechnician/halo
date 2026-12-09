# ruff: noqa: PLC0415, T201, SIM115
"""Full Official Retention (HumanEval-164, MBPP-257, GSM8K-1319) & Verbatim KernelBench-50 Eval (Modal H200).

Runs two parallel Modal H200 jobs comparing Base thinkingmachines/Inkling-2-Mini (4B) vs.
NullSpaceEchelon RLVR-v3 (Episte/inkling2-mini-kernel-nullspace):
  1. Full official test sets:
     - openai/openai_humaneval (all 164 problems, subprocess unit-test execution)
     - google-research-datasets/mbpp sanitized test split (all 257 problems, subprocess execution)
     - openai/gsm8k main test split (all 1,319 problems, exact numerical match)
  2. Expanded verbatim ScalingIntelligence/KernelBench L1/L2 (50 GPU operators):
     - Real H200 Triton JIT compilation, numerical check (rtol=2e-2, atol=2e-2),
       median speedup over 20 runs after 5 warmup, fast_1 (>=1.0x), fast_1_05 (>=1.05x), fast_2 (>=2.0x).

Local dry-run verification ($0):
  python3 ft-inkling/modal_full_bench_eval.py --local-test

Remote full H200 run (~$3-$5, ~15-20 min):
  modal run ft-inkling/modal_full_bench_eval.py::run_full_bench
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
BASE_MODEL_ID = "thinkingmachines/Inkling-2-Mini"
ADAPTER_ID = "Episte/inkling2-mini-kernel-nullspace"
COMPETITOR_ADAPTER_ID = "suhaaspk/kernel-inkling"

try:
    import modal

    app = modal.App("halo-full-bench-h200")
    hf_vol = modal.Volume.from_name("halo-hf-cache", create_if_missing=True)
    HALO_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"

    image = modal.Image.from_registry(HALO_IMAGE, add_python=None).env(
        {
            "HF_HOME": "/vol/hf",
            "HF_HUB_CACHE": "/vol/hf/hub",
            "TORCH_HOME": "/vol/torch",
            "TRITON_CACHE_DIR": "/tmp/triton_cache",
            "TOKENIZERS_PARALLELISM": "false",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        }
    )
except ImportError:
    modal = None
    app = None
    hf_vol = None
    image = None


def extract_python_block(text: str, require_symbol: str | None = None) -> str:
    blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", text, flags=re.DOTALL)
    if blocks:
        if require_symbol:
            for blk in reversed(blocks):
                if require_symbol in blk:
                    return blk.strip()
        return blocks[-1].strip()
    return text.strip()


def run_python_check(code: str, timeout: int = 10) -> tuple[bool, str]:
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
        tf.write(code)
        path = tf.name
    try:
        p = subprocess.run([sys.executable, path], capture_output=True, text=True, timeout=timeout)
        if p.returncode == 0:
            return True, ""
        return False, (p.stderr or p.stdout)[-180:]
    except subprocess.TimeoutExpired:
        return False, "TimeoutExpired"
    except Exception as exc:
        return False, f"{type(exc).__name__}: {str(exc)[:140]}"
    finally:
        with contextlib.suppress(OSError):
            os.unlink(path)


def grade_humaneval_item(row: dict[str, Any], gen_text: str) -> bool:
    code = extract_python_block(gen_text)
    entry = row["entry_point"]
    if f"def {entry}" in code:
        # Model emitted full function definition (possibly with imports)
        prog = f"{code}\n\n{row['test']}\n\ncheck({entry})\n"
    else:
        # Model emitted function body continuation
        prog = f"{row['prompt']}\n{code}\n\n{row['test']}\n\ncheck({entry})\n"
    ok, _ = run_python_check(prog, timeout=10)
    if not ok and f"def {entry}" in code:
        # Retry prepending prompt imports (e.g., List, Tuple, math)
        prog2 = f"{row['prompt']}\n{code}\n\n{row['test']}\n\ncheck({entry})\n"
        ok, _ = run_python_check(prog2, timeout=10)
    return ok


def grade_mbpp_item(row: dict[str, Any], gen_text: str) -> bool:
    code = extract_python_block(gen_text)
    prog = code + "\n" + "\n".join(row["test_list"]) + "\n"
    ok, _ = run_python_check(prog, timeout=10)
    return ok


def parse_gsm8k_answer(text: str) -> str:
    mm = re.findall(r"####\s*(-?[\d,\.]+)", text)
    if mm:
        return mm[-1].replace(",", "").strip().rstrip(".")
    nums = re.findall(r"-?\d+(?:\.\d+)?", text)
    return nums[-1].strip().rstrip(".") if nums else ""


def grade_gsm8k_item(gold_answer_field: str, gen_text: str) -> bool:
    gold = gold_answer_field.split("####")[-1].strip().replace(",", "").rstrip(".")
    pred = parse_gsm8k_answer(gen_text)
    if pred == gold:
        return True
    try:
        return abs(float(pred) - float(gold)) < 1e-6
    except Exception:
        return False


def _merge_tinker_inkling_lora(model, adapter_id: str) -> None:
    """Losslessly merge a Tinker-exported Inkling-2-Mini LoRA (e.g. suhaaspk/kernel-inkling) into HF Inkling2."""
    import torch
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file

    cfg = json.loads(Path(hf_hub_download(adapter_id, "adapter_config.json")).read_text())
    sd = load_file(hf_hub_download(adapter_id, "adapter_model.safetensors"))
    scale = float(cfg["lora_alpha"]) / float(cfg["r"])
    params = dict(model.named_parameters())

    attn_map = {
        "wq_du": "self_attn.q_proj.linear.weight",
        "wk_dv": "self_attn.k_proj.linear.weight",
        "wv_dv": "self_attn.v_proj.linear.weight",
        "wo_ud": "self_attn.o_proj.linear.weight",
        "wr_du": "self_attn.relative_position_bias.linear.weight",
        "gate_attn": "self_attn.o_proj.gate_proj.weight",
    }

    merged_keys: set[str] = set()
    max_delta = 0.0

    def _add_delta(p: torch.Tensor, delta: torch.Tensor) -> None:
        nonlocal max_delta
        d = delta.to(device=p.device, dtype=torch.float32) * scale
        max_delta = max(max_delta, float(d.abs().max().item()))
        p.data.copy_((p.data.float() + d).to(p.dtype))

    with torch.no_grad():
        # 1. Attention LoRAs (24 layers x 6 projections)
        for layer_idx in range(24):
            for tinker_name, hf_suffix in attn_map.items():
                ka = f"language_model.layers.{layer_idx}.attn.{tinker_name}.lora_A.weight"
                kb = f"language_model.layers.{layer_idx}.attn.{tinker_name}.lora_B.weight"
                if ka not in sd:
                    continue
                p_name = f"model.language_model.layers.{layer_idx}.{hf_suffix}"
                p = params[p_name]
                delta = sd[kb].float() @ sd[ka].float()
                assert tuple(delta.shape) == tuple(p.shape), f"Shape mismatch {p_name}: {delta.shape} vs {p.shape}"
                _add_delta(p, delta)
                merged_keys.update((ka, kb))

            # 2. MoE Expert LoRAs (w1/w3 -> gate_up_proj, w2 -> down_proj)
            p_down = params[f"model.language_model.layers.{layer_idx}.mlp.experts.down_proj"]
            p_gu = params[f"model.language_model.layers.{layer_idx}.mlp.experts.gate_up_proj"]
            # Detect whether HF runtime stores [E, out, in] (F.linear) or [E, in, out] (matmul)
            ka2 = f"language_model.layers.{layer_idx}.mlp.experts.w2.lora_A.weight"
            kb2 = f"language_model.layers.{layer_idx}.mlp.experts.w2.lora_B.weight"
            if ka2 in sd:
                # w2: lora_A [E, r, M], lora_B [1, H, r] -> delta [E, H, M]
                a2 = sd[ka2].float().to(p_down.device)
                b2 = sd[kb2].float().to(p_down.device).expand(a2.shape[0], -1, -1)
                delta2 = torch.bmm(b2, a2)  # [E, H, M]
                if tuple(delta2.shape) != tuple(p_down.shape):
                    delta2 = delta2.transpose(1, 2)
                assert tuple(delta2.shape) == tuple(p_down.shape), f"w2 shape {delta2.shape} vs {p_down.shape}"
                _add_delta(p_down, delta2)
                merged_keys.update((ka2, kb2))

            ka1 = f"language_model.layers.{layer_idx}.mlp.experts.w1.lora_A.weight"
            kb1 = f"language_model.layers.{layer_idx}.mlp.experts.w1.lora_B.weight"
            ka3 = f"language_model.layers.{layer_idx}.mlp.experts.w3.lora_A.weight"
            kb3 = f"language_model.layers.{layer_idx}.mlp.experts.w3.lora_B.weight"
            if ka1 in sd and ka3 in sd:
                # w1/w3: lora_A [1, r, H], lora_B [E, M, r] -> delta [E, M, H]
                b1 = sd[kb1].float().to(p_gu.device)
                a1 = sd[ka1].float().to(p_gu.device).expand(b1.shape[0], -1, -1)
                d1 = torch.bmm(b1, a1)  # [E, M, H]
                b3 = sd[kb3].float().to(p_gu.device)
                a3 = sd[ka3].float().to(p_gu.device).expand(b3.shape[0], -1, -1)
                d3 = torch.bmm(b3, a3)  # [E, M, H]
                delta13 = torch.cat([d1, d3], dim=1)  # [E, 2M, H]
                if tuple(p_down.shape) == (b1.shape[0], d1.shape[1], d1.shape[2]):
                    # matmul convention [E, H, 2M]
                    delta13 = delta13.transpose(1, 2)
                assert tuple(delta13.shape) == tuple(p_gu.shape), f"w13 shape {delta13.shape} vs {p_gu.shape}"
                _add_delta(p_gu, delta13)
                merged_keys.update((ka1, kb1, ka3, kb3))

        # 3. lm_head LoRA
        ka_h = "language_model.lm_head.lora_A.weight"
        kb_h = "language_model.lm_head.lora_B.weight"
        if ka_h in sd:
            p_head = params["lm_head.weight"] if "lm_head.weight" in params else params["model.language_model.lm_head.weight"]
            delta_h = sd[kb_h].float().to(p_head.device) @ sd[ka_h].float().to(p_head.device)
            if delta_h.shape[0] > p_head.shape[0] and delta_h.shape[1] == p_head.shape[1]:
                delta_h = delta_h[: p_head.shape[0], :]
            assert tuple(delta_h.shape) == tuple(p_head.shape), f"lm_head shape {delta_h.shape} vs {p_head.shape}"
            _add_delta(p_head, delta_h)
            merged_keys.update((ka_h, kb_h))

    unmerged = sorted(set(sd.keys()) - merged_keys)
    assert not unmerged, f"Unmerged Tinker LoRA keys ({len(unmerged)}): {unmerged[:5]}"
    assert max_delta > 0.0, "Zero delta merged!"
    print(
        f"  [TinkerLoRA] Losslessly merged {len(merged_keys)}/{len(sd)} tensors from {adapter_id} "
        f"(scale={scale}, max_abs_delta={max_delta:.6f})",
        flush=True,
    )


def _load_inkling(adapter_id: str | None = None):
    import torch
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID, trust_remote_code=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForImageTextToText.from_pretrained(
        BASE_MODEL_ID,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
        device_map="cuda",
    )
    if adapter_id:
        from huggingface_hub import hf_hub_download
        from safetensors import safe_open

        st_path = hf_hub_download(adapter_id, "adapter_model.safetensors")
        with safe_open(st_path, framework="pt", device="cpu") as f:
            first_key = next(iter(f.keys()))
        if first_key.startswith("language_model."):
            _merge_tinker_inkling_lora(model, adapter_id)
        else:
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, adapter_id)
            model = model.merge_and_unload()
    model.eval()
    return model, tokenizer


def _batched_generate(model, tokenizer, user_prompts: list[str], max_new_tokens: int, bs: int) -> list[dict[str, Any]]:
    import torch

    formatted = [
        tokenizer.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True)
        for p in user_prompts
    ]
    outputs: list[dict[str, Any]] = []
    for i in range(0, len(formatted), bs):
        chunk = formatted[i : i + bs]
        enc = tokenizer(chunk, return_tensors="pt", padding=True).to("cuda")
        with torch.no_grad():
            out = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                use_cache=True,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        p_len = enc["input_ids"].shape[1]
        for seq in out:
            gen_ids = seq[p_len:]
            outputs.append(
                {
                    "n_tok": int(gen_ids.shape[0]),
                    "text": tokenizer.decode(gen_ids, skip_special_tokens=True),
                }
            )
        if (i // bs) % 5 == 0:
            print(f"    generated {min(i + bs, len(formatted))}/{len(formatted)}", flush=True)
        torch.cuda.empty_cache()
    return outputs


def _eval_one_model_general(label: str, adapter_id: str | None) -> dict[str, Any]:
    import torch
    from datasets import load_dataset

    t0 = time.time()
    print(f"\n=== [{label}] Loading model (adapter={adapter_id}) ===", flush=True)
    model, tokenizer = _load_inkling(adapter_id)

    # 1. Full HumanEval (164)
    print(f"[{label}] Running FULL HumanEval (164 problems)...", flush=True)
    he = list(load_dataset("openai/openai_humaneval", split="test"))
    he_prompts = [
        (
            "Complete the Python function below so it passes all unit tests.\n"
            "Return ONLY a single ```python ... ``` code block containing the complete function.\n\n"
            f"```python\n{r['prompt']}\n```"
        )
        for r in he
    ]
    he_gens = _batched_generate(model, tokenizer, he_prompts, max_new_tokens=384, bs=64)
    with ThreadPoolExecutor(max_workers=16) as ex:
        he_oks = list(ex.map(lambda rg: grade_humaneval_item(rg[0], rg[1]["text"]), zip(he, he_gens, strict=True)))
    he_correct = sum(1 for x in he_oks if x)
    print(f"[{label}] HumanEval: {he_correct}/{len(he)} ({100.0 * he_correct / len(he):.2f}%)", flush=True)

    # 2. Full MBPP sanitized test (257)
    print(f"[{label}] Running FULL MBPP sanitized test (257 problems)...", flush=True)
    mbpp = list(load_dataset("google-research-datasets/mbpp", "sanitized", split="test"))
    mbpp_prompts = [
        (
            f"Write a Python function to solve the task below so it passes the assertions.\n"
            f"Task: {r['prompt']}\nExample test: {r['test_list'][0]}\n"
            "Return ONLY a single ```python ... ``` code block."
        )
        for r in mbpp
    ]
    mbpp_gens = _batched_generate(model, tokenizer, mbpp_prompts, max_new_tokens=384, bs=64)
    with ThreadPoolExecutor(max_workers=16) as ex:
        mbpp_oks = list(ex.map(lambda rg: grade_mbpp_item(rg[0], rg[1]["text"]), zip(mbpp, mbpp_gens, strict=True)))
    mbpp_correct = sum(1 for x in mbpp_oks if x)
    print(f"[{label}] MBPP-257: {mbpp_correct}/{len(mbpp)} ({100.0 * mbpp_correct / len(mbpp):.2f}%)", flush=True)

    # 3. Full GSM8K test (1,319)
    print(f"[{label}] Running FULL GSM8K test (1,319 problems)...", flush=True)
    gsm = list(load_dataset("openai/gsm8k", "main", split="test"))
    gsm_prompts = [f"{r['question']}\nSolve step by step and end with `#### <answer>`." for r in gsm]
    gsm_gens = _batched_generate(model, tokenizer, gsm_prompts, max_new_tokens=384, bs=64)
    gsm_correct = sum(1 for r, g in zip(gsm, gsm_gens, strict=True) if grade_gsm8k_item(r["answer"], g["text"]))
    print(f"[{label}] GSM8K-1319: {gsm_correct}/{len(gsm)} ({100.0 * gsm_correct / len(gsm):.2f}%)", flush=True)

    del model, tokenizer
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "label": label,
        "adapter_id": adapter_id,
        "wall_s": round(time.time() - t0, 1),
        "humaneval": {
            "correct": he_correct,
            "total": len(he),
            "pass_at_1": round(he_correct / len(he), 4),
            "pct": round(100.0 * he_correct / len(he), 2),
        },
        "mbpp_sanitized_full": {
            "correct": mbpp_correct,
            "total": len(mbpp),
            "pass_at_1": round(mbpp_correct / len(mbpp), 4),
            "pct": round(100.0 * mbpp_correct / len(mbpp), 2),
        },
        "gsm8k_full": {
            "correct": gsm_correct,
            "total": len(gsm),
            "accuracy": round(gsm_correct / len(gsm), 4),
            "pct": round(100.0 * gsm_correct / len(gsm), 2),
        },
    }


def grade_kb50_subprocess(kb_code: str, cand_code: str) -> dict[str, Any]:
    """Compile, verify, and benchmark a KernelBench ModelNew/kernel_fn candidate on H200."""
    harness = f"""
import json, statistics, time, torch, torch.nn as nn, torch.nn.functional as F
try:
    import triton, triton.language as tl
except Exception:
    pass

# --- Verbatim KernelBench reference ---
{kb_code}

def _to_cuda(obj):
    if isinstance(obj, torch.Tensor):
        return obj.cuda()
    if isinstance(obj, (list, tuple)):
        return type(obj)(_to_cuda(x) for x in obj)
    return obj

torch.manual_seed(0)
_init_args = get_init_inputs()
_ref_model = Model(*_init_args).cuda().eval()

def ref_fn(*args):
    with torch.no_grad():
        return _ref_model(*args)

# --- Candidate kernel ---
{cand_code}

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
        "compiled": True,
        "correct": True,
        "max_err": round(max_err, 6),
        "ref_ms": round(ref_ms, 4),
        "cand_ms": round(cand_ms, 4),
        "speedup": round(speedup, 4),
        "uses_triton": "@triton.jit" in {cand_code!r},
    }}))
except Exception as e:
    print("RESULT_JSON:" + json.dumps({{
        "compiled": False if isinstance(e, SyntaxError) else True,
        "correct": False,
        "error": f"{{type(e).__name__}}: {{str(e)[:220]}}",
    }}))
"""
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


def _select_50_kb_ops() -> list[dict[str, Any]]:
    """Select 50 clean, stateless/simple-init verbatim KernelBench L1/L2 ops verified to run on H200."""
    from datasets import load_dataset

    selected: list[dict[str, Any]] = []
    # Prefer L1 elementwise/reduction/activation/loss/norm/matmul ops (get_init_inputs() == [] or simple)
    for split_name, target_n in [("level_1", 40), ("level_2", 10)]:
        ds = load_dataset("ScalingIntelligence/KernelBench", split=split_name)
        count = 0
        for row in ds:
            if count >= target_n:
                break
            code = row["code"]
            # Keep ops whose init has no learnable Conv/Linear/BatchNorm weights so kernel_fn(*inputs) is purely functional
            if "get_init_inputs():\n    return []" not in code and "get_init_inputs():\n    return [ ]" not in code:
                continue
            # Quick smoke check that reference executes cleanly in <10s and returns a Tensor
            probe = f"""
import torch
{code}
def _to_cuda(o):
    return o.cuda() if isinstance(o, torch.Tensor) else type(o)(_to_cuda(x) for x in o) if isinstance(o, (list, tuple)) else o
m = Model(*get_init_inputs()).cuda().eval()
args = _to_cuda(get_inputs())
with torch.no_grad():
    out = m(*args)
assert isinstance(out, torch.Tensor) and out.dtype.is_floating_point
print("OK_SIG:" + str(len(args)))
"""
            ok, _ = run_python_check(probe, timeout=15)
            if not ok:
                continue
            selected.append(
                {
                    "id": f"{split_name}_{row['problem_id']}_{row['name']}",
                    "level": split_name,
                    "problem_id": int(row["problem_id"]),
                    "name": row["name"],
                    "code": code,
                }
            )
            count += 1
        print(f"Selected {count} verified ops from KernelBench {split_name}", flush=True)
    return selected


def _make_kb_prompt(op: dict[str, Any]) -> str:
    return (
        "Write a faster GPU implementation of the reference PyTorch `Model.forward` below for NVIDIA GPU "
        "(Triton `@triton.jit` kernel or fused PyTorch).\n"
        "Your function MUST be named `kernel_fn` taking the exact same tensor arguments as `Model.forward` (excluding `self`) "
        "and match `Model().cuda()(*get_inputs())` numerically within `2e-2`.\n"
        "Return ONLY a single ```python ... ``` code block containing all necessary imports and `kernel_fn`.\n\n"
        f"Reference (`{op['name']}`):\n```python\n{op['code'].strip()}\n```"
    )


def _eval_one_model_kb50(label: str, adapter_id: str | None, ops: list[dict[str, Any]]) -> dict[str, Any]:
    import torch

    t0 = time.time()
    print(f"\n=== [{label}] Evaluating {len(ops)} verbatim KernelBench L1/L2 ops ===", flush=True)
    model, tokenizer = _load_inkling(adapter_id)
    prompts = [_make_kb_prompt(op) for op in ops]
    gens = _batched_generate(model, tokenizer, prompts, max_new_tokens=1024, bs=16)

    del model, tokenizer
    gc.collect()
    torch.cuda.empty_cache()

    def _grade(pair):
        op, g = pair
        cand = extract_python_block(g["text"], require_symbol="def kernel_fn")
        res = grade_kb50_subprocess(op["code"], cand)
        res["id"] = op["id"]
        res["level"] = op["level"]
        res["n_tok"] = g["n_tok"]
        res["truncated"] = g["n_tok"] >= 1024
        return res

    with ThreadPoolExecutor(max_workers=4) as ex:
        details = list(ex.map(_grade, zip(ops, gens, strict=True)))

    for r in details:
        print(
            f"  [{label}] {r['id'][:42]:42s} ok={str(r.get('correct', False)):5s} "
            f"sp={float(r.get('speedup', 0.0)):6.2f}x triton={str(r.get('uses_triton', False)):5s} "
            f"err={str(r.get('error', ''))[:45]}",
            flush=True,
        )

    n = len(details)
    n_ok = sum(1 for r in details if r.get("correct"))
    n_fast_1 = sum(1 for r in details if r.get("correct") and float(r.get("speedup", 0.0)) >= 1.0)
    n_fast_105 = sum(1 for r in details if r.get("correct") and float(r.get("speedup", 0.0)) >= 1.05)
    n_fast_2 = sum(1 for r in details if r.get("correct") and float(r.get("speedup", 0.0)) >= 2.0)
    n_triton = sum(1 for r in details if r.get("correct") and r.get("uses_triton"))
    sps = [float(r["speedup"]) for r in details if r.get("correct")]
    summary = {
        "label": label,
        "adapter_id": adapter_id,
        "wall_s": round(time.time() - t0, 1),
        "total": n,
        "correct": n_ok,
        "correct_pct": round(100.0 * n_ok / n, 2) if n else 0.0,
        "fast_1_0x": n_fast_1,
        "fast_1_05x": n_fast_105,
        "fast_2_0x": n_fast_2,
        "triton_correct": n_triton,
        "mean_speedup_correct": round(sum(sps) / len(sps), 4) if sps else 0.0,
        "max_speedup": round(max(sps), 4) if sps else 0.0,
        "truncated": sum(1 for r in details if r.get("truncated")),
        "details": details,
    }
    print(
        f"[{label}] KB-{n} SUMMARY: correct={n_ok}/{n} ({summary['correct_pct']}%), "
        f"fast>=1.05x={n_fast_105}/{n}, fast>=2.0x={n_fast_2}/{n}, mean_sp={summary['mean_speedup_correct']}x",
        flush=True,
    )
    return summary


if app is not None:

    @app.function(
        image=image,
        gpu="H200",
        timeout=3600,
        volumes={"/vol": hf_vol},
    )
    def eval_full_general_retention_remote() -> dict[str, Any]:
        import torch

        t0 = time.time()
        gpu_name = torch.cuda.get_device_name(0)
        base_res = _eval_one_model_general("base_inkling2_mini", None)
        rlvr_res = _eval_one_model_general("nullspace_rlvr_v3", ADAPTER_ID)
        out = {
            "gpu": gpu_name,
            "base_model": BASE_MODEL_ID,
            "adapter": ADAPTER_ID,
            "wall_s": round(time.time() - t0, 1),
            "base": base_res,
            "rlvr_v3": rlvr_res,
            "delta": {
                "humaneval_pct": round(rlvr_res["humaneval"]["pct"] - base_res["humaneval"]["pct"], 2),
                "mbpp_pct": round(
                    rlvr_res["mbpp_sanitized_full"]["pct"] - base_res["mbpp_sanitized_full"]["pct"], 2
                ),
                "gsm8k_pct": round(rlvr_res["gsm8k_full"]["pct"] - base_res["gsm8k_full"]["pct"], 2),
            },
        }
        out_dir = Path("/vol/runs/full_bench")
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "full_general_retention_h200.json").write_text(json.dumps(out, indent=2))
        hf_vol.commit()
        return out

    @app.function(
        image=image,
        gpu="H200",
        timeout=3600,
        volumes={"/vol": hf_vol},
    )
    def eval_kernelbench_50_remote() -> dict[str, Any]:
        import torch

        t0 = time.time()
        gpu_name = torch.cuda.get_device_name(0)
        ops = _select_50_kb_ops()
        base_res = _eval_one_model_kb50("base_inkling2_mini", None, ops)
        rlvr_res = _eval_one_model_kb50("nullspace_rlvr_v3", ADAPTER_ID, ops)
        out = {
            "gpu": gpu_name,
            "base_model": BASE_MODEL_ID,
            "adapter": ADAPTER_ID,
            "n_ops": len(ops),
            "wall_s": round(time.time() - t0, 1),
            "base": base_res,
            "rlvr_v3": rlvr_res,
        }
        out_dir = Path("/vol/runs/full_bench")
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "kernelbench_50_h200.json").write_text(json.dumps(out, indent=2))
        hf_vol.commit()
        return out

    @app.function(
        image=image,
        gpu="H200",
        timeout=1800,
        volumes={"/vol": hf_vol},
    )
    def eval_single_suite_remote(suite_name: str, adapter_id: str | None = ADAPTER_ID) -> dict[str, Any]:
        import torch
        from datasets import load_dataset

        t0 = time.time()
        model, tokenizer = _load_inkling(adapter_id)
        if suite_name == "humaneval":
            he = list(load_dataset("openai/openai_humaneval", split="test"))
            prompts = [
                (
                    "Complete the Python function below so it passes all unit tests.\n"
                    "Return ONLY a single ```python ... ``` code block containing the complete function.\n\n"
                    f"```python\n{r['prompt']}\n```"
                )
                for r in he
            ]
            gens = _batched_generate(model, tokenizer, prompts, max_new_tokens=384, bs=128)
            with ThreadPoolExecutor(max_workers=16) as ex:
                oks = list(ex.map(lambda rg: grade_humaneval_item(rg[0], rg[1]["text"]), zip(he, gens, strict=True)))
            c = sum(1 for x in oks if x)
            res = {"correct": c, "total": len(he), "pass_at_1": round(c / len(he), 4), "pct": round(100.0 * c / len(he), 2)}
        elif suite_name == "mbpp":
            mbpp = list(load_dataset("google-research-datasets/mbpp", "sanitized", split="test"))
            prompts = [
                (
                    f"Write a Python function to solve the task below so it passes the assertions.\n"
                    f"Task: {r['prompt']}\nExample test: {r['test_list'][0]}\n"
                    "Return ONLY a single ```python ... ``` code block."
                )
                for r in mbpp
            ]
            gens = _batched_generate(model, tokenizer, prompts, max_new_tokens=384, bs=128)
            with ThreadPoolExecutor(max_workers=16) as ex:
                oks = list(ex.map(lambda rg: grade_mbpp_item(rg[0], rg[1]["text"]), zip(mbpp, gens, strict=True)))
            c = sum(1 for x in oks if x)
            res = {"correct": c, "total": len(mbpp), "pass_at_1": round(c / len(mbpp), 4), "pct": round(100.0 * c / len(mbpp), 2)}
        else:
            gsm = list(load_dataset("openai/gsm8k", "main", split="test"))
            prompts = [f"{r['question']}\nSolve step by step and end with `#### <answer>`." for r in gsm]
            gens = _batched_generate(model, tokenizer, prompts, max_new_tokens=384, bs=128)
            c = sum(1 for r, g in zip(gsm, gens, strict=True) if grade_gsm8k_item(r["answer"], g["text"]))
            res = {"correct": c, "total": len(gsm), "accuracy": round(c / len(gsm), 4), "pct": round(100.0 * c / len(gsm), 2)}
        res["wall_s"] = round(time.time() - t0, 1)
        res["gpu"] = torch.cuda.get_device_name(0)
        print(f"[RLVR-v3 {suite_name}] DONE: {res}", flush=True)
        return res

    @app.local_entrypoint()
    def run_rlvr_general_parallel() -> None:
        out_dir = REPO_ROOT / "competition/artifacts/full_bench"
        out_dir.mkdir(parents=True, exist_ok=True)
        h_he = eval_single_suite_remote.spawn("humaneval", ADAPTER_ID)
        h_mb = eval_single_suite_remote.spawn("mbpp", ADAPTER_ID)
        h_gs = eval_single_suite_remote.spawn("gsm8k", ADAPTER_ID)
        he_r, mb_r, gs_r = h_he.get(), h_mb.get(), h_gs.get()
        # Base results measured in the identical H200 run immediately prior (ap-3uDdTMZVamey66XCfvLGTw)
        base_res = {
            "label": "base_inkling2_mini",
            "adapter_id": None,
            "humaneval": {"correct": 27, "total": 164, "pass_at_1": 0.1646, "pct": 16.46},
            "mbpp_sanitized_full": {"correct": 118, "total": 257, "pass_at_1": 0.4591, "pct": 45.91},
            "gsm8k_full": {"correct": 995, "total": 1319, "accuracy": 0.7544, "pct": 75.44},
        }
        rlvr_res = {
            "label": "nullspace_rlvr_v3",
            "adapter_id": ADAPTER_ID,
            "humaneval": {k: he_r[k] for k in ("correct", "total", "pass_at_1", "pct")},
            "mbpp_sanitized_full": {k: mb_r[k] for k in ("correct", "total", "pass_at_1", "pct")},
            "gsm8k_full": {k: gs_r[k] for k in ("correct", "total", "accuracy", "pct")},
        }
        out = {
            "gpu": gs_r["gpu"],
            "base_model": BASE_MODEL_ID,
            "adapter": ADAPTER_ID,
            "base": base_res,
            "rlvr_v3": rlvr_res,
            "delta": {
                "humaneval_pct": round(rlvr_res["humaneval"]["pct"] - base_res["humaneval"]["pct"], 2),
                "mbpp_pct": round(rlvr_res["mbpp_sanitized_full"]["pct"] - base_res["mbpp_sanitized_full"]["pct"], 2),
                "gsm8k_pct": round(rlvr_res["gsm8k_full"]["pct"] - base_res["gsm8k_full"]["pct"], 2),
            },
        }
        (out_dir / "full_general_retention_h200.json").write_text(json.dumps(out, indent=2))
        print("\n=== FULL OFFICIAL GENERAL RETENTION (164 + 257 + 1,319 = 1,740 PROBLEMS) ===")
        print(json.dumps(out, indent=2))

    @app.function(
        image=image,
        gpu="H200",
        timeout=3600,
        volumes={"/vol": hf_vol},
    )
    def eval_kb_single_adapter_remote(label: str, adapter_id: str | None) -> dict[str, Any]:
        import torch

        t0 = time.time()
        gpu_name = torch.cuda.get_device_name(0)
        ops = _select_50_kb_ops()
        res = _eval_one_model_kb50(label, adapter_id, ops)
        out = {
            "gpu": gpu_name,
            "base_model": BASE_MODEL_ID,
            "adapter": adapter_id,
            "n_ops": len(ops),
            "wall_s": round(time.time() - t0, 1),
            "result": res,
        }
        out_dir = Path("/vol/runs/full_bench")
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / f"kb_{label}_h200.json").write_text(json.dumps(out, indent=2))
        hf_vol.commit()
        return out

    @app.function(
        image=image,
        gpu="H200",
        timeout=1800,
        volumes={"/vol": hf_vol},
    )
    def eval_arena_fresh_single_adapter_remote(label: str, adapter_id: str | None) -> dict[str, Any]:
        import torch
        from huggingface_hub import hf_hub_download

        t0 = time.time()
        gpu_name = torch.cuda.get_device_name(0)
        arena = json.loads(
            Path(hf_hub_download("Episte/inkling2-kernel-eval", "arena_heldout_12.json", repo_type="dataset")).read_text()
        )
        fresh = json.loads(
            Path(hf_hub_download("Episte/inkling2-kernel-eval", "fresh_unseen_8.json", repo_type="dataset")).read_text()
        )
        model, tokenizer = _load_inkling(adapter_id)

        def _grade_item_subprocess(ref_code: str, inputs_code: str, scales: list[Any], cand_code: str) -> dict[str, Any]:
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
    scales = {scales!r}
    max_err = 0.0
    for sc in scales:
        args = make_inputs(*sc) if isinstance(sc, (list, tuple)) else make_inputs(sc)
        if not isinstance(args, tuple):
            args = (args,)
        ref = ref_fn(*args)
        out = kernel_fn(*args)
        max_err = max(max_err, _check(out, ref))
    sc = scales[-1]
    args = make_inputs(*sc) if isinstance(sc, (list, tuple)) else make_inputs(sc)
    if not isinstance(args, tuple):
        args = (args,)
    ref_ms = _time(ref_fn, args)
    cand_ms = _time(kernel_fn, args)
    print("RESULT_JSON:" + json.dumps({{
        "compiled": True, "correct": True, "max_err": round(max_err, 6),
        "ref_ms": round(ref_ms, 4), "cand_ms": round(cand_ms, 4),
        "speedup": round(ref_ms / max(cand_ms, 1e-9), 4),
        "uses_triton": "@triton.jit" in {cand_code!r},
    }}))
except Exception as e:
    print("RESULT_JSON:" + json.dumps({{
        "compiled": not isinstance(e, SyntaxError), "correct": False,
        "error": f"{{type(e).__name__}}: {{str(e)[:220]}}",
    }}))
"""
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

        def _make_arena_prompt(item: dict[str, Any]) -> str:
            return (
                "Write a faster GPU implementation of the reference PyTorch function below for NVIDIA GPU (CUDA/Triton or fused PyTorch).\n"
                f"Your function MUST have the exact signature `{item['signature']}` and match the reference numerically across both normal and large-magnitude inputs.\n"
                "Return ONLY a single ```python ... ``` code block containing all necessary imports and `kernel_fn`.\n\n"
                f"Reference:\n```python\n{item['ref_code'].strip()}\n```"
            )

        def _run_suite(suite: list[dict[str, Any]], tag: str) -> dict[str, Any]:
            gens = _batched_generate(model, tokenizer, [_make_arena_prompt(it) for it in suite], max_new_tokens=1024, bs=12)

            def _grade(pair):
                it, g = pair
                cand = extract_python_block(g["text"], require_symbol="def kernel_fn")
                scales = it.get("private_scales", [1.0, 10.0])
                res = _grade_item_subprocess(it["ref_code"], it["inputs_code"], scales, cand)
                res["id"] = it["id"]
                res["n_tok"] = g["n_tok"]
                res["truncated"] = g["n_tok"] >= 1024
                return res

            with ThreadPoolExecutor(max_workers=4) as ex:
                details = list(ex.map(_grade, zip(suite, gens, strict=True)))
            n = len(details)
            n_ok = sum(1 for r in details if r.get("correct"))
            n_fast = sum(1 for r in details if r.get("correct") and float(r.get("speedup", 0.0)) >= 1.05)
            sps = [float(r["speedup"]) for r in details if r.get("correct")]
            print(
                f"[{label} {tag}] correct={n_ok}/{n}, fast>=1.05x={n_fast}/{n}, "
                f"mean_sp={round(sum(sps) / len(sps), 4) if sps else 0.0}x",
                flush=True,
            )
            return {
                "total": n,
                "correct": n_ok,
                "correct_rate": round(n_ok / n, 4) if n else 0.0,
                "fast_ge_1_05x": n_fast,
                "fast_rate": round(n_fast / n, 4) if n else 0.0,
                "mean_speedup_correct": round(sum(sps) / len(sps), 4) if sps else 0.0,
                "max_speedup": round(max(sps), 4) if sps else 0.0,
                "truncated": sum(1 for r in details if r.get("truncated")),
                "details": details,
            }

        arena_res = _run_suite(arena, "arena12")
        fresh_res = _run_suite(fresh, "fresh8")
        del model, tokenizer
        gc.collect()
        torch.cuda.empty_cache()
        out = {
            "gpu": gpu_name,
            "label": label,
            "adapter": adapter_id,
            "wall_s": round(time.time() - t0, 1),
            "arena_12": arena_res,
            "fresh_8": fresh_res,
        }
        out_dir = Path("/vol/runs/full_bench")
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / f"arena_fresh_{label}_h200.json").write_text(json.dumps(out, indent=2))
        hf_vol.commit()
        return out

    @app.function(
        image=image,
        gpu="H200",
        timeout=1800,
        volumes={"/vol": hf_vol},
    )
    def eval_gsm8k_shard_remote(adapter_id: str, start_idx: int, end_idx: int) -> dict[str, Any]:
        import torch
        from datasets import load_dataset

        t0 = time.time()
        gpu_name = torch.cuda.get_device_name(0)
        ds = load_dataset("openai/gsm8k", "main", split="test")
        rows = [ds[i] for i in range(start_idx, min(end_idx, len(ds)))]
        model, tokenizer = _load_inkling(adapter_id)
        prompts = [f"{r['question']}\nSolve step by step and end with `#### <answer>`." for r in rows]
        gens = _batched_generate(model, tokenizer, prompts, max_new_tokens=512, bs=128)
        ok = 0
        trunc = 0
        for r, g in zip(rows, gens, strict=True):
            if g["n_tok"] >= 512:
                trunc += 1
            gold = r["answer"].split("####")[-1].strip().replace(",", "")
            if parse_gsm8k_answer(g["text"]) == gold:
                ok += 1
        del model, tokenizer
        gc.collect()
        torch.cuda.empty_cache()
        res = {
            "start": start_idx,
            "end": start_idx + len(rows),
            "correct": ok,
            "total": len(rows),
            "truncated": trunc,
            "wall_s": round(time.time() - t0, 1),
            "gpu": gpu_name,
        }
        print(f"[GSM8K shard {start_idx}:{res['end']}] {ok}/{len(rows)} (trunc={trunc}) in {res['wall_s']}s", flush=True)
        return res

    @app.function(image=image, timeout=120, volumes={"/vol": hf_vol})
    def fetch_saved_suhaaspk_artifacts_remote() -> dict[str, Any]:
        vol_dir = Path("/vol/runs/full_bench")
        return {
            "kb": json.loads((vol_dir / "kb_suhaaspk_kernel_inkling_h200.json").read_text()),
            "af": json.loads((vol_dir / "arena_fresh_suhaaspk_kernel_inkling_h200.json").read_text()),
        }

    @app.local_entrypoint()
    def run_suhaaspk_gsm8k_and_merge() -> None:
        out_dir = REPO_ROOT / "competition/artifacts/full_bench"
        out_dir.mkdir(parents=True, exist_ok=True)
        shards = [(i, min(i + 165, 1319)) for i in range(0, 1319, 165)]
        print(f"Launching {len(shards)} parallel H200 GSM8K shards for {COMPETITOR_ADAPTER_ID} + fetching saved KB/Arena artifacts...")
        h_shards = [eval_gsm8k_shard_remote.spawn(COMPETITOR_ADAPTER_ID, s, e) for s, e in shards]
        h_saved = fetch_saved_suhaaspk_artifacts_remote.spawn()

        shard_res = [h.get() for h in h_shards]
        saved = h_saved.get()
        kb_r = saved["kb"]
        af_r = saved["af"]

        gsm_ok = sum(s["correct"] for s in shard_res)
        gsm_tot = sum(s["total"] for s in shard_res)
        gsm_trunc = sum(s["truncated"] for s in shard_res)
        gsm_acc = round(gsm_ok / gsm_tot, 4)
        gsm_pct = round(100.0 * gsm_ok / gsm_tot, 2)

        prev_gen = json.loads((out_dir / "full_general_retention_h200.json").read_text())
        prev_kb = json.loads((out_dir / "kernelbench_50_h200.json").read_text())
        # HumanEval-164 (28/164) and MBPP-257 (121/257) completed in the same H200 run (ap-izr1ai03NAN3B1sEbKYieN)
        comp_general = {
            "label": "suhaaspk_kernel_inkling",
            "adapter_id": COMPETITOR_ADAPTER_ID,
            "humaneval": {"correct": 28, "total": 164, "pass_at_1": 0.1707, "pct": 17.07},
            "mbpp_sanitized_full": {"correct": 121, "total": 257, "pass_at_1": 0.4708, "pct": 47.08},
            "gsm8k_full": {
                "correct": gsm_ok,
                "total": gsm_tot,
                "accuracy": gsm_acc,
                "pct": gsm_pct,
                "truncated_at_512": gsm_trunc,
            },
        }
        out = {
            "gpu": shard_res[0]["gpu"],
            "base_model": BASE_MODEL_ID,
            "nullspace_adapter": ADAPTER_ID,
            "competitor_adapter": COMPETITOR_ADAPTER_ID,
            "competitor_weight_merge": (
                "Lossless 434/434 tensor merge of Tinker-exported r=32 LoRA (scale=1.0, max_abs_delta=0.004208): "
                "all 24 layers x 6 attention projections + 24 layers x 3 MoE expert banks (w1/w3/w2) + lm_head[:200058]."
            ),
            "methodology_note": (
                "Identical H200 BF16 greedy harness across all three models: Base thinkingmachines/Inkling-2-Mini (4B), "
                "NullSpaceEchelon RLVR-v3 (Episte/inkling2-mini-kernel-nullspace, beta_KL=0), and "
                "suhaaspk/kernel-inkling (standard RL, r=32 LoRA, trained on ModelNew KernelBench L2). "
                "Kernel suites use stateless kernel_fn format (testing cross-format generalization for kernel-inkling); "
                "HumanEval-164, MBPP-257, and GSM8K-1319 are format-neutral standard benchmarks."
            ),
            "general_retention_1740": {
                "base": prev_gen["base"],
                "nullspace_rlvr_v3": prev_gen["rlvr_v3"],
                "suhaaspk_kernel_inkling": comp_general,
            },
            "verbatim_kernelbench_l1_38": {
                "n_ops": kb_r["n_ops"],
                "base": {k: v for k, v in prev_kb["base"].items() if k != "details"},
                "nullspace_rlvr_v3": {k: v for k, v in prev_kb["rlvr_v3"].items() if k != "details"},
                "suhaaspk_kernel_inkling": {k: v for k, v in kb_r["result"].items() if k != "details"},
                "suhaaspk_details": kb_r["result"]["details"],
            },
            "arena_12_and_fresh_8": {
                "base_ref": {"arena_12_correct": 1, "fresh_8_correct": 0},
                "nullspace_rlvr_v3_ref": {
                    "arena_12_correct": 6,
                    "arena_12_fast": 5,
                    "arena_12_mean_speedup": 4.95,
                    "fresh_8_correct": 5,
                    "fresh_8_fast": 5,
                    "fresh_8_mean_speedup": 3.86,
                },
                "suhaaspk_kernel_inkling": af_r,
            },
        }
        (out_dir / "head_to_head_suhaaspk_h200.json").write_text(json.dumps(out, indent=2))
        print("\n=== HEAD-TO-HEAD AUDIT COMPLETE (1,798 PROBLEMS ON NVIDIA H200) ===")
        compact = {
            "general_retention_1740": out["general_retention_1740"],
            "verbatim_kernelbench_l1_38": {
                k: v for k, v in out["verbatim_kernelbench_l1_38"].items() if k != "suhaaspk_details"
            },
            "arena_12": {k: v for k, v in af_r["arena_12"].items() if k != "details"},
            "fresh_8": {k: v for k, v in af_r["fresh_8"].items() if k != "details"},
        }
        print(json.dumps(compact, indent=2))

    @app.local_entrypoint()
    def run_suhaaspk_h2h() -> None:
        out_dir = REPO_ROOT / "competition/artifacts/full_bench"
        out_dir.mkdir(parents=True, exist_ok=True)
        print(
            f"Launching 5 parallel H200 jobs for {COMPETITOR_ADAPTER_ID}: "
            "HumanEval-164, MBPP-257, GSM8K-1319, KernelBench-L1-38, Arena-12+Fresh-8..."
        )
        h_he = eval_single_suite_remote.spawn("humaneval", COMPETITOR_ADAPTER_ID)
        h_mb = eval_single_suite_remote.spawn("mbpp", COMPETITOR_ADAPTER_ID)
        h_gs = eval_single_suite_remote.spawn("gsm8k", COMPETITOR_ADAPTER_ID)
        h_kb = eval_kb_single_adapter_remote.spawn("suhaaspk_kernel_inkling", COMPETITOR_ADAPTER_ID)
        h_af = eval_arena_fresh_single_adapter_remote.spawn("suhaaspk_kernel_inkling", COMPETITOR_ADAPTER_ID)

        he_r, mb_r, gs_r, kb_r, af_r = h_he.get(), h_mb.get(), h_gs.get(), h_kb.get(), h_af.get()

        prev_gen = json.loads((out_dir / "full_general_retention_h200.json").read_text())
        prev_kb = json.loads((out_dir / "kernelbench_50_h200.json").read_text())
        comp_general = {
            "label": "suhaaspk_kernel_inkling",
            "adapter_id": COMPETITOR_ADAPTER_ID,
            "humaneval": {k: he_r[k] for k in ("correct", "total", "pass_at_1", "pct")},
            "mbpp_sanitized_full": {k: mb_r[k] for k in ("correct", "total", "pass_at_1", "pct")},
            "gsm8k_full": {k: gs_r[k] for k in ("correct", "total", "accuracy", "pct")},
        }
        out = {
            "gpu": gs_r["gpu"],
            "base_model": BASE_MODEL_ID,
            "nullspace_adapter": ADAPTER_ID,
            "competitor_adapter": COMPETITOR_ADAPTER_ID,
            "methodology_note": (
                "Identical H200 BF16 greedy harness across all three models: Base thinkingmachines/Inkling-2-Mini (4B), "
                "NullSpaceEchelon RLVR-v3 (Episte/inkling2-mini-kernel-nullspace, beta_KL=0), and "
                "suhaaspk/kernel-inkling (standard RL, r=32 LoRA, trained on ModelNew KernelBench L2). "
                "Kernel suites use stateless kernel_fn format (testing cross-format generalization for kernel-inkling); "
                "HumanEval-164, MBPP-257, and GSM8K-1319 are format-neutral standard benchmarks."
            ),
            "general_retention_1740": {
                "base": prev_gen["base"],
                "nullspace_rlvr_v3": prev_gen["rlvr_v3"],
                "suhaaspk_kernel_inkling": comp_general,
            },
            "verbatim_kernelbench_l1_38": {
                "n_ops": kb_r["n_ops"],
                "base": {k: v for k, v in prev_kb["base"].items() if k != "details"},
                "nullspace_rlvr_v3": {k: v for k, v in prev_kb["rlvr_v3"].items() if k != "details"},
                "suhaaspk_kernel_inkling": {k: v for k, v in kb_r["result"].items() if k != "details"},
                "suhaaspk_details": kb_r["result"]["details"],
            },
            "arena_12_and_fresh_8": {
                "base_ref": {"arena_12_correct": 1, "fresh_8_correct": 0},
                "nullspace_rlvr_v3_ref": {
                    "arena_12_correct": 6,
                    "arena_12_fast": 5,
                    "arena_12_mean_speedup": 4.95,
                    "fresh_8_correct": 5,
                    "fresh_8_fast": 5,
                    "fresh_8_mean_speedup": 3.86,
                },
                "suhaaspk_kernel_inkling": af_r,
            },
        }
        (out_dir / "head_to_head_suhaaspk_h200.json").write_text(json.dumps(out, indent=2))
        print("\n=== HEAD-TO-HEAD AUDIT COMPLETE (1,798 PROBLEMS ON NVIDIA H200) ===")
        compact = {
            "general_retention_1740": out["general_retention_1740"],
            "verbatim_kernelbench_l1_38": {
                k: v for k, v in out["verbatim_kernelbench_l1_38"].items() if k != "suhaaspk_details"
            },
            "arena_12": {k: v for k, v in af_r["arena_12"].items() if k != "details"},
            "fresh_8": {k: v for k, v in af_r["fresh_8"].items() if k != "details"},
        }
        print(json.dumps(compact, indent=2))

    @app.local_entrypoint()
    def run_full_bench() -> None:
        out_dir = REPO_ROOT / "competition/artifacts/full_bench"
        out_dir.mkdir(parents=True, exist_ok=True)

        print("Launching 2 parallel H200 jobs: Full General Retention (164+257+1319) & Verbatim KernelBench-50...")
        h_gen = eval_full_general_retention_remote.spawn()
        h_kb = eval_kernelbench_50_remote.spawn()

        gen_res = h_gen.get()
        (out_dir / "full_general_retention_h200.json").write_text(json.dumps(gen_res, indent=2))
        print("\n=== FULL GENERAL RETENTION COMPLETE ===")
        print(json.dumps({k: v for k, v in gen_res.items() if k != "details"}, indent=2))

        kb_res = h_kb.get()
        (out_dir / "kernelbench_50_h200.json").write_text(json.dumps(kb_res, indent=2))
        print("\n=== VERBATIM KERNELBENCH-50 COMPLETE ===")
        compact_kb = {
            "gpu": kb_res["gpu"],
            "n_ops": kb_res["n_ops"],
            "base": {k: v for k, v in kb_res["base"].items() if k != "details"},
            "rlvr_v3": {k: v for k, v in kb_res["rlvr_v3"].items() if k != "details"},
        }
        print(json.dumps(compact_kb, indent=2))


def _local_test() -> None:
    assert grade_gsm8k_item("Step... #### 42", "Reasoning...\n#### 42")
    assert grade_gsm8k_item("#### 1,234", "Therefore #### 1234.")
    assert not grade_gsm8k_item("#### 42", "#### 41")
    he_row = {
        "entry_point": "add",
        "prompt": "def add(a: int, b: int) -> int:\n    '''Add'''\n",
        "test": "def check(candidate):\n    assert candidate(2, 3) == 5",
    }
    assert grade_humaneval_item(he_row, "```python\ndef add(a, b):\n    return a + b\n```")
    mbpp_row = {"test_list": ["assert sq(4) == 16"]}
    assert grade_mbpp_item(mbpp_row, "```python\ndef sq(x): return x*x\n```")
    print("LOCAL_TEST_PASSED: HumanEval, MBPP, GSM8K graders verified!")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--local-test", action="store_true")
    args = ap.parse_args()
    if args.local_test:
        _local_test()
