# ruff: noqa: PLC0415, T201, B905, B023, SIM115, E741
"""Modal H200 frontier & competition-cementing suite for Halo ft-inkling.

Jobs (runnable in parallel):
  1. reproduce_public_notoken: Zero-token public reproduce of ft-inkling/eval.py --mode both
  2. run_rlvr_v4b: Replay-mixed (v1-v3 + 44 clean-room) + incremental-Q (expand_nullspace_bases) RLVR-v4b
  3. run_3seed_tuned_baseline: 3-seed NullSpaceEchelon vs tuned AdamW+KL(0.05)+replay mix
  4. run_qwen3_transfer_and_kb_l2l3: Cross-architecture Qwen3-8B continual RL + KernelBench L2/L3 fused ops
"""
from __future__ import annotations

import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path

import modal

APP_NAME = "halo-ft-inkling-frontier"
HALO_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
BASE_MODEL = "thinkingmachines/Inkling-2-Mini"
V3_ADAPTER = "Episte/inkling2-mini-kernel-nullspace"
DATA_REPO = "Episte/inkling2-kernel-rlvr-data"
EVAL_REPO = "Episte/inkling2-kernel-eval"

app = modal.App(APP_NAME)
hf_vol = modal.Volume.from_name("halo-hf-cache", create_if_missing=True)
hf_secret = modal.Secret.from_name("huggingface-secret")

REPO_ROOT = Path(__file__).resolve().parents[1]

image = (
    modal.Image.from_registry(HALO_IMAGE, add_python=None)
    .env(
        {
            "HF_HOME": "/vol/hf",
            "HF_HUB_CACHE": "/vol/hf/hub",
            "TORCH_HOME": "/vol/torch",
            "TRITON_CACHE_DIR": "/tmp/triton_cache",
            "TOKENIZERS_PARALLELISM": "false",
        }
    )
    .add_local_file(str(REPO_ROOT / "halo/optimizers/nullspace_echelon.py"), "/root/ft_code/nullspace_echelon.py")
    .add_local_file(str(REPO_ROOT / "halo/optimizers/nullspace_echelon.py"), "/workspace/halo/optimizers/nullspace_echelon.py")
    .add_local_file(str(REPO_ROOT / "ft-inkling/eval.py"), "/root/ft_code/eval_harness.py")
    .add_local_file(str(REPO_ROOT / "ft-inkling/data/kernelbench_eval_12.json"), "/root/ft_code/kernelbench_eval_12.json")
)

RUN_DIR = Path("/vol/runs/frontier")
R4_DIR = Path("/vol/runs/round4")

SYSTEM_PROMPT = (
    "You are a Triton GPU kernel engineer. Write a complete, self-contained Python module "
    "implementing the requested PyTorch operator as a fused Triton kernel. "
    "Output ONLY a single ```python ... ``` code block defining the required entry function "
    "(and any @triton.jit helper kernels). Use float32 accumulators for reductions/norms/exp, "
    "handle arbitrary non-power-of-2 shapes with proper masks, and do not include markdown prose."
)

# 8 harder KernelBench L2/L3 fused multi-op operators (verbatim multi-op PyTorch blocks)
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
            "import torch\n"
            "import torch.nn.functional as F\n"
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
            "import torch\n"
            "import torch.nn.functional as F\n"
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
            "import torch\n"
            "import torch.nn.functional as F\n"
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
            "import torch\n"
            "import torch.nn.functional as F\n"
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


def _verify_custom_kernel(code: str, item: dict) -> dict:
    """Subprocess-isolated verification for KernelBench L2/L3 multi-op items."""
    import tempfile

    runner = (
        "import json, time, traceback, torch\n"
        f"{item['ref_code']}\n"
        f"{code}\n"
        f"fn = {item['entry']}\n"
        "try:\n"
        "    for sc in (1.0, 10.0):\n"
        "        args = make_inputs(sc)\n"
        "        out = fn(*args)\n"
        "        ref = ref_fn(*args)\n"
        "        if out.shape != ref.shape:\n"
        "            raise AssertionError(f'shape mismatch {out.shape} vs {ref.shape}')\n"
        "        diff = (out.float() - ref.float()).abs().max().item()\n"
        "        tol = 5e-2 if sc == 1.0 else 5e-1\n"
        "        if not torch.isfinite(out).all() or diff > tol:\n"
        "            raise AssertionError(f'scale={sc} diff={diff:.4e} > {tol}')\n"
        "    args = make_inputs(1.0)\n"
        "    for _ in range(3):\n"
        "        fn(*args); ref_fn(*args)\n"
        "    torch.cuda.synchronize()\n"
        "    t0 = time.perf_counter()\n"
        "    for _ in range(20):\n"
        "        ref_fn(*args)\n"
        "    torch.cuda.synchronize()\n"
        "    t_ref = time.perf_counter() - t0\n"
        "    t0 = time.perf_counter()\n"
        "    for _ in range(20):\n"
        "        fn(*args)\n"
        "    torch.cuda.synchronize()\n"
        "    t_ker = time.perf_counter() - t0\n"
        "    sp = t_ref / max(t_ker, 1e-9)\n"
        "    print('VERDICT:' + json.dumps({'correct': True, 'speedup': round(sp, 3), 'fast': sp >= 1.05}))\n"
        "except Exception as e:\n"
        "    print('VERDICT:' + json.dumps({'correct': False, 'speedup': 0.0, 'fast': False, 'error': f'{type(e).__name__}: {str(e)[:200]}'}))\n"
    )
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
        tf.write(runner)
        path = tf.name
    try:
        proc = subprocess.run([sys.executable, path], capture_output=True, text=True, timeout=60)
        for line in reversed(proc.stdout.splitlines()):
            if line.startswith("VERDICT:"):
                return json.loads(line[len("VERDICT:") :])
        return {"correct": False, "speedup": 0.0, "fast": False, "error": (proc.stderr or proc.stdout)[-200:]}
    except Exception as exc:
        return {"correct": False, "speedup": 0.0, "fast": False, "error": f"{type(exc).__name__}: {exc}"}
    finally:
        if os.path.exists(path):
            os.unlink(path)


def _item_prompt_and_code(item: dict, eval_harness) -> tuple[str, str]:
    prompt = item.get("prompt") or item.get("instruction") or (eval_harness.make_prompt(item) if "ref_code" in item else "")
    code = item.get("cand_code") or item.get("code") or item.get("completion") or item.get("output") or ""
    return prompt, code


def _bind_nullspace_optimizer(model, nse, bases: dict, lr: float, rank: int = 32):
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = nse.NullSpaceEchelon(trainable, lr=lr, weight_decay=0.0, rank=rank)
    norm_bases = {k.replace("base_model.model.", ""): v for k, v in bases.items()}
    param_to_name = {id(p): n for n, p in model.named_parameters() if p.requires_grad}
    bound = 0
    for p in trainable:
        pname = param_to_name[id(p)]
        if "lora_B" in pname or "lora_b" in pname:
            continue
        q_mat = None
        for key, table in (
            (pname, bases),
            (pname.replace("base_model.model.", ""), norm_bases),
            (pname.rsplit(".", 1)[0], bases),
            (pname.rsplit(".", 1)[0].replace("base_model.model.", ""), norm_bases),
        ):
            if key in table:
                q_mat = table[key]
                break
        if q_mat is not None and p.ndim == 2 and q_mat.shape[0] == p.shape[1] and q_mat.shape[1] < p.shape[1]:
            optimizer.set_nullspace_basis(p, q_mat.to(p.device))
            bound += 1
    print(f"Bound {bound}/{len(trainable)} LoRA params to nullspace bases", flush=True)
    return optimizer, bound


def _capture_replay_basis_from_texts(model, tokenizer, nse, texts: list[str], max_rank: int = 32) -> dict:
    """Capture activation basis via capture_looped_replay_basis (works on both looped & standard models)."""
    replay_batches = []
    for i in range(0, min(len(texts), 24), 2):
        enc = tokenizer(texts[i : i + 2], return_tensors="pt", padding=True, truncation=True, max_length=512)
        replay_batches.append({"input_ids": enc["input_ids"].cuda(), "attention_mask": enc["attention_mask"].cuda()})
    model.eval()
    return nse.capture_looped_replay_basis(model, replay_batches, max_rank=max_rank, energy_threshold=0.999)


def _eval_model_full(model, tokenizer, eval_harness, tag: str, kb_suite: list[dict], eval_l2l3: bool = False) -> dict:
    from huggingface_hub import hf_hub_download

    arena = json.load(open(hf_hub_download(EVAL_REPO, "arena_heldout_12.json", repo_type="dataset")))
    fresh = json.load(open(hf_hub_download(EVAL_REPO, "fresh_unseen_8.json", repo_type="dataset")))
    res = {
        "tag": tag,
        "arena": eval_harness.eval_kernel_suite(model, tokenizer, arena, f"{tag}-arena", 1024),
        "fresh": eval_harness.eval_kernel_suite(model, tokenizer, fresh, f"{tag}-fresh", 1024),
        "kernelbench": eval_harness.eval_kernel_suite(model, tokenizer, kb_suite, f"{tag}-kb12", 1024),
        "gsm8k": eval_harness.eval_gsm8k(model, tokenizer, 32),
        "mbpp": eval_harness.eval_mbpp(model, tokenizer, 16),
    }
    if eval_l2l3:
        import torch

        model.eval()
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        l2_details = []
        for item in KERNELBENCH_L2L3_8:
            chat = tokenizer.apply_chat_template(
                [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": item["prompt"]}],
                tokenize=False,
                add_generation_prompt=True,
            )
            enc = tokenizer([chat], return_tensors="pt").to(model.device)
            with torch.no_grad():
                out = model.generate(
                    **enc,
                    max_new_tokens=1024,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                )
            txt = tokenizer.decode(out[0][enc["input_ids"].shape[1] :], skip_special_tokens=True)
            code = eval_harness.extract_code(txt)
            v = _verify_custom_kernel(code, item)
            v["id"] = item["id"]
            v["level"] = item["level"]
            l2_details.append(v)
        n_ok = sum(1 for d in l2_details if d["correct"])
        n_fast = sum(1 for d in l2_details if d["fast"])
        sps = [d["speedup"] for d in l2_details if d["correct"]]
        res["kernelbench_l2l3"] = {
            "correct": n_ok,
            "fast": n_fast,
            "total": len(l2_details),
            "mean_speedup": round(sum(sps) / len(sps), 3) if sps else 0.0,
            "details": l2_details,
        }
    # Strip verbose details for compact summary while preserving ids
    return res


@app.function(image=image, gpu="H200", timeout=2400, volumes={"/vol": hf_vol})
def reproduce_public_notoken_remote() -> dict:
    """Zero-token clean-container verification of canonical ft-inkling/eval.py against public HF repos."""
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.pop("HF_TOKEN", None)
    env.pop("HUGGING_FACE_HUB_TOKEN", None)
    env["EVAL_N_GSM"] = "32"
    env["EVAL_N_MBPP"] = "16"
    t0 = time.perf_counter()
    proc = subprocess.run(
        [sys.executable, "/root/ft_code/eval_harness.py", "--mode", "both", "--report_to", "none"],
        env=env,
        capture_output=True,
        text=True,
    )
    elapsed_min = round((time.perf_counter() - t0) / 60.0, 2)
    log_path = RUN_DIR / "public_notoken_reproduce_h200.log"
    log_path.write_text(proc.stdout + "\n" + proc.stderr)
    summary = {"rc": proc.returncode, "elapsed_min": elapsed_min, "log_path": str(log_path)}
    for line in proc.stdout.splitlines():
        if line.startswith("RESULTS_BASE_JSON:"):
            summary["base"] = json.loads(line[len("RESULTS_BASE_JSON:") :])
        elif line.startswith("RESULTS_FINAL_JSON:"):
            summary["final"] = json.loads(line[len("RESULTS_FINAL_JSON:") :])
    (RUN_DIR / "public_notoken_reproduce_h200.json").write_text(json.dumps(summary, indent=2))
    hf_vol.commit()
    return {"rc": proc.returncode, "elapsed_min": elapsed_min, "has_base": "base" in summary, "has_final": "final" in summary}


@app.function(image=image, gpu="H200", timeout=5400, volumes={"/vol": hf_vol}, secrets=[hf_secret])
def run_rlvr_v4b_incremental_q_remote(sft_lr: float = 3e-4, grpo_steps: int = 12, grpo_lr: float = 1.2e-3) -> dict:
    """Replay-mixed (v1-v3 + 44 clean-room) + Incremental-Q NullSpaceEchelon SFT-v4b + GRPO-v4b."""
    sys.path.insert(0, "/root/ft_code")
    import eval_harness
    import nullspace_echelon as nse
    import torch
    import torch.nn.functional as F
    from datasets import load_dataset
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    t0 = time.perf_counter()
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    kb_suite = json.loads(Path("/root/ft_code/kernelbench_eval_12.json").read_text())

    # 1. Load 1:1 replay mix: v1-v3 verified kernels + 44 clean-room verified attack kernels
    r4_items = [json.loads(l) for l in (R4_DIR / "verified_sft_v4.jsonl").read_text().splitlines() if l.strip()]
    v13_ds = load_dataset(DATA_REPO, split="train")
    v13_items = []
    for row in v13_ds:
        p = row.get("prompt") or row.get("instruction") or ""
        c = row.get("completion") or row.get("code") or row.get("output") or ""
        if p and c:
            v13_items.append({"id": row.get("id", f"v13_{len(v13_items)}"), "prompt": p, "code": c})
    random.Random(42).shuffle(v13_items)
    replay_v13 = v13_items[: len(r4_items)]  # 1:1 mix
    sft_mix = r4_items + replay_v13
    random.Random(42).shuffle(sft_mix)

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    base = AutoModelForImageTextToText.from_pretrained(
        BASE_MODEL, trust_remote_code=True, torch_dtype=torch.bfloat16, device_map="cuda"
    )
    model = PeftModel.from_pretrained(base, V3_ADAPTER, is_trainable=True)

    # 2. Incremental Q expansion: Q_expanded = orth([Q_general, 0.5 * Q_v13_kernels], max_rank=64)
    q_general = torch.load(R4_DIR / "replay_bases_240.pt", map_location="cpu", weights_only=True)
    kernel_texts = [
        tokenizer.apply_chat_template([{"role": "user", "content": _item_prompt_and_code(x, eval_harness)[0]}], tokenize=False, add_generation_prompt=True)
        for x in (replay_v13 if replay_v13 else r4_items)[:16]
    ]
    q_kernels = _capture_replay_basis_from_texts(model, tokenizer, nse, kernel_texts, max_rank=16)
    q_expanded = nse.expand_nullspace_bases(q_general, q_kernels, max_rank=64, new_weight=0.5)
    torch.save({k: v.cpu() for k, v in q_expanded.items()}, RUN_DIR / "replay_bases_expanded_240.pt")

    # 3. 1-epoch NullSpaceEchelon SFT-v4b with Q_expanded
    opt, bound_sft = _bind_nullspace_optimizer(model, nse, q_expanded, lr=sft_lr, rank=32)
    model.train()
    sft_losses = []
    for item in sft_mix:
        u_prompt, code = _item_prompt_and_code(item, eval_harness)
        if not u_prompt or not code:
            continue
        if "```" not in code:
            code = f"```python\n{code.strip()}\n```"
        msgs = [
            {"role": "user", "content": u_prompt},
            {"role": "assistant", "content": code},
        ]
        full = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
        prompt_only = tokenizer.apply_chat_template(msgs[:1], tokenize=False, add_generation_prompt=True)
        enc = tokenizer(full, return_tensors="pt", truncation=True, max_length=1536).to("cuda")
        p_len = len(tokenizer(prompt_only, truncation=True, max_length=1536)["input_ids"])
        labels = enc["input_ids"].clone()
        labels[:, :p_len] = -100
        opt.zero_grad()
        loss = model(**enc, labels=labels).loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sft_losses.append(round(float(loss.item()), 4))

    sft_dir = RUN_DIR / "sft_v4b_adapter"
    model.save_pretrained(str(sft_dir))
    hf_vol.commit()

    # 4. 12-step online execution-verified GRPO-v4b with Q_expanded
    opt_rl, _ = _bind_nullspace_optimizer(model, nse, q_expanded, lr=grpo_lr, rank=32)
    grpo_prompts = [x for x in r4_items if x.get("ref_code") and x.get("inputs_code")]
    grpo_log = []
    for step in range(grpo_steps):
        item = grpo_prompts[step % len(grpo_prompts)]
        u_prompt, _ = _item_prompt_and_code(item, eval_harness)
        chat = tokenizer.apply_chat_template(
            [{"role": "user", "content": u_prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )
        enc = tokenizer([chat], return_tensors="pt").to("cuda")
        p_len = enc["input_ids"].shape[1]
        model.eval()
        with torch.no_grad():
            gens = model.generate(
                **enc,
                max_new_tokens=900,
                do_sample=True,
                temperature=0.7,
                top_p=0.95,
                num_return_sequences=4,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        rewards = []
        for seq in gens:
            txt = tokenizer.decode(seq[p_len:], skip_special_tokens=True)
            code = eval_harness.extract_code(txt)
            v = eval_harness.grade_kernel_subprocess(
                item["ref_code"], item["inputs_code"], item.get("scales", [1.0, 10.0]), code
            )
            r = (1.0 + min(float(v.get("speedup", 0.0)), 4.0) * 0.25) if v.get("correct") else -0.5
            rewards.append(r)
        mean_r = sum(rewards) / len(rewards)
        std_r = (sum((r - mean_r) ** 2 for r in rewards) / len(rewards)) ** 0.5
        advs = [(r - mean_r) / (std_r + 1e-6) for r in rewards]
        model.train()
        opt_rl.zero_grad()
        step_loss = 0.0
        for seq, adv in zip(gens, advs):
            if abs(adv) < 1e-4:
                continue
            inp = seq.unsqueeze(0)
            logits = model(input_ids=inp).logits[:, p_len - 1 : -1, :]
            tgt = inp[:, p_len:]
            lp = F.log_softmax(logits.float(), dim=-1).gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
            loss_i = -(adv * lp.mean()) / len(gens)
            loss_i.backward()
            step_loss += float(loss_i.item())
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt_rl.step()
        grpo_log.append({"step": step, "id": item["id"], "mean_reward": round(mean_r, 3), "loss": round(step_loss, 4)})

    out_adapter = RUN_DIR / "rlvr_v4b_adapter"
    model.save_pretrained(str(out_adapter))
    model = model.merge_and_unload()
    eval_res = _eval_model_full(model, tokenizer, eval_harness, "rlvr_v4b", kb_suite, eval_l2l3=True)
    out = {
        "sft_n": len(sft_mix),
        "sft_loss_start": sft_losses[0],
        "sft_loss_end": sft_losses[-1],
        "q_expanded_layers": len(q_expanded),
        "grpo_log": grpo_log,
        "eval": eval_res,
        "elapsed_min": round((time.perf_counter() - t0) / 60.0, 2),
    }
    (RUN_DIR / "rlvr_v4b_eval.json").write_text(json.dumps(out, indent=2))
    hf_vol.commit()
    return {
        "elapsed_min": out["elapsed_min"],
        "arena": {k: v for k, v in eval_res["arena"].items() if k != "details"},
        "fresh": {k: v for k, v in eval_res["fresh"].items() if k != "details"},
        "kernelbench": {k: v for k, v in eval_res["kernelbench"].items() if k != "details"},
        "kernelbench_l2l3": {k: v for k, v in eval_res["kernelbench_l2l3"].items() if k != "details"},
        "mbpp": eval_res["mbpp"],
        "gsm8k": eval_res["gsm8k"],
    }


@app.function(image=image, gpu="H200", timeout=5400, volumes={"/vol": hf_vol}, secrets=[hf_secret])
def run_3seed_tuned_baseline_remote(seeds: list[int] | None = None) -> dict:
    """3-seed controlled comparison: NullSpaceEchelon vs Tuned AdamW + KL(0.05) + GSM8K/MBPP replay mix."""
    sys.path.insert(0, "/root/ft_code")
    import eval_harness
    import nullspace_echelon as nse
    import torch
    import torch.nn.functional as F
    from datasets import load_dataset
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    seeds = seeds or [42, 137, 2026]
    t0 = time.perf_counter()
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    r4_items = [json.loads(l) for l in (R4_DIR / "verified_sft_v4.jsonl").read_text().splitlines() if l.strip()]
    gsm_rep = list(load_dataset("openai/gsm8k", "main", split="train").select(range(20)))
    mbpp_rep = list(load_dataset("google-research-datasets/mbpp", "sanitized", split="train").select(range(20)))
    replay_texts = [f"Question: {r['question']}\nAnswer: {r['answer']}" for r in gsm_rep] + [
        f"Task: {r['prompt']}\n```python\n{r['code']}\n```" for r in mbpp_rep
    ]
    q_general = torch.load(R4_DIR / "replay_bases_240.pt", map_location="cpu", weights_only=True)

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    from huggingface_hub import hf_hub_download

    arena = json.load(open(hf_hub_download(EVAL_REPO, "arena_heldout_12.json", repo_type="dataset")))
    fresh = json.load(open(hf_hub_download(EVAL_REPO, "fresh_unseen_8.json", repo_type="dataset")))

    results = {"seeds": seeds, "arms": {"nullspace_echelon": [], "tuned_adamw_kl_replay": []}}

    for seed in seeds:
        for arm in ("nullspace_echelon", "tuned_adamw_kl_replay"):
            torch.manual_seed(seed)
            random.seed(seed)
            base = AutoModelForImageTextToText.from_pretrained(
                BASE_MODEL, trust_remote_code=True, torch_dtype=torch.bfloat16, device_map="cuda"
            )
            model = PeftModel.from_pretrained(base, V3_ADAPTER, is_trainable=True)

            # Reference logits snapshot on replay texts for KL penalty in tuned AdamW arm
            ref_model = None
            if arm == "tuned_adamw_kl_replay":
                opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4, weight_decay=0.01)
            else:
                opt, _ = _bind_nullspace_optimizer(model, nse, q_general, lr=3e-4, rank=32)

            subset = list(r4_items)
            random.Random(seed).shuffle(subset)
            subset = subset[:24]
            model.train()
            for idx, item in enumerate(subset):
                u_prompt, code = _item_prompt_and_code(item, eval_harness)
                if "```" not in code:
                    code = f"```python\n{code.strip()}\n```"
                msgs = [
                    {"role": "user", "content": u_prompt},
                    {"role": "assistant", "content": code},
                ]
                full = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
                enc = tokenizer(full, return_tensors="pt", truncation=True, max_length=1024).to("cuda")
                opt.zero_grad()
                out_fwd = model(**enc, labels=enc["input_ids"])
                loss = out_fwd.loss
                if arm == "tuned_adamw_kl_replay":
                    # Explicit 1:1 replay loss + KL anchor to initial adapter weights (L2/KL trust region beta=0.05)
                    rep_enc = tokenizer(
                        replay_texts[(seed + idx) % len(replay_texts)],
                        return_tensors="pt",
                        truncation=True,
                        max_length=512,
                    ).to("cuda")
                    rep_loss = model(**rep_enc, labels=rep_enc["input_ids"]).loss
                    with model.disable_adapter(), torch.no_grad():
                        ref_logits = model(**rep_enc).logits.detach()
                    cur_logits = model(**rep_enc).logits
                    kl = F.kl_div(
                        F.log_softmax(cur_logits.float(), dim=-1),
                        F.softmax(ref_logits.float(), dim=-1),
                        reduction="batchmean",
                    )
                    loss = 0.5 * loss + 0.5 * rep_loss + 0.05 * kl
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()

            merged = model.merge_and_unload()
            arm_res = {
                "seed": seed,
                "arena": {k: v for k, v in eval_harness.eval_kernel_suite(merged, tokenizer, arena, f"{arm}-s{seed}-a", 1024).items() if k != "details"},
                "fresh": {k: v for k, v in eval_harness.eval_kernel_suite(merged, tokenizer, fresh, f"{arm}-s{seed}-f", 1024).items() if k != "details"},
                "mbpp": eval_harness.eval_mbpp(merged, tokenizer, 16),
                "gsm8k": eval_harness.eval_gsm8k(merged, tokenizer, 32),
            }
            results["arms"][arm].append(arm_res)
            del merged, model, base, ref_model
            torch.cuda.empty_cache()

    def _agg(rows, path_fn):
        vals = [path_fn(r) for r in rows]
        m = sum(vals) / len(vals)
        sd = (sum((v - m) ** 2 for v in vals) / len(vals)) ** 0.5
        return {"mean": round(m, 3), "std": round(sd, 3), "values": vals}

    results["summary"] = {
        arm: {
            "arena_correct": _agg(rows, lambda r: r["arena"]["correct"]),
            "fresh_correct": _agg(rows, lambda r: r["fresh"]["correct"]),
            "mbpp_pass_at_1": _agg(rows, lambda r: r["mbpp"]["pass_at_1"]),
            "gsm8k_acc": _agg(rows, lambda r: r["gsm8k"]["accuracy"]),
        }
        for arm, rows in results["arms"].items()
    }
    results["elapsed_min"] = round((time.perf_counter() - t0) / 60.0, 2)
    (RUN_DIR / "three_seed_tuned_baseline.json").write_text(json.dumps(results, indent=2))
    hf_vol.commit()
    return results["summary"]


@app.function(image=image, gpu="H200", timeout=5400, volumes={"/vol": hf_vol}, secrets=[hf_secret])
def run_qwen3_transfer_and_kb_l2l3_remote(model_id: str = "Qwen/Qwen3-8B") -> dict:
    """Cross-architecture transfer (non-looped Qwen3-8B) + harder KernelBench L2/L3 fused multi-op eval."""
    sys.path.insert(0, "/root/ft_code")
    import eval_harness
    import nullspace_echelon as nse
    import torch
    from datasets import load_dataset
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer

    t0 = time.perf_counter()
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    kb_suite = json.loads(Path("/root/ft_code/kernelbench_eval_12.json").read_text())
    r4_items = [json.loads(l) for l in (R4_DIR / "verified_sft_v4.jsonl").read_text().splitlines() if l.strip()]

    out = {"model_id": model_id}

    # Part A: Evaluate Inkling-2-Mini Base vs RLVR-v3 on harder KernelBench L2/L3 (8 fused ops)
    ink_tok = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=True)
    if ink_tok.pad_token_id is None:
        ink_tok.pad_token = ink_tok.eos_token
    ink_tok.padding_side = "left"
    ink_base = AutoModelForImageTextToText.from_pretrained(
        BASE_MODEL, trust_remote_code=True, torch_dtype=torch.bfloat16, device_map="cuda"
    )
    ink_v3 = PeftModel.from_pretrained(ink_base, V3_ADAPTER).merge_and_unload()
    out["inkling2_rlvr_v3_kb_l2l3"] = _eval_model_full(ink_v3, ink_tok, eval_harness, "ink_v3_l2l3", kb_suite[:1], eval_l2l3=True)["kernelbench_l2l3"]
    del ink_v3, ink_base
    torch.cuda.empty_cache()

    # Part B: Cross-architecture transfer on non-looped Qwen3-8B (Base vs NullSpaceEchelon vs AdamW)
    q_tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if q_tok.pad_token_id is None:
        q_tok.pad_token = q_tok.eos_token
    q_tok.padding_side = "left"

    gsm_tr = list(load_dataset("openai/gsm8k", "main", split="train").select(range(16)))
    mbpp_tr = list(load_dataset("google-research-datasets/mbpp", "sanitized", split="train").select(range(16)))
    rep_texts = [f"Question: {r['question']}\nAnswer: {r['answer']}" for r in gsm_tr] + [
        f"Task: {r['prompt']}\n```python\n{r['code']}\n```" for r in mbpp_tr
    ]

    for arm in ("base", "nullspace_echelon", "adamw"):
        q_model = AutoModelForCausalLM.from_pretrained(
            model_id, trust_remote_code=True, torch_dtype=torch.bfloat16, device_map="cuda"
        )
        if arm != "base":
            lcfg = LoraConfig(
                r=16,
                lora_alpha=32,
                target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
                lora_dropout=0.0,
                bias="none",
                task_type="CAUSAL_LM",
            )
            q_model = get_peft_model(q_model, lcfg)
            if arm == "nullspace_echelon":
                q_bases = _capture_replay_basis_from_texts(q_model, q_tok, nse, rep_texts, max_rank=32)
                opt, _ = _bind_nullspace_optimizer(q_model, nse, q_bases, lr=3e-4, rank=32)
            else:
                opt = torch.optim.AdamW([p for p in q_model.parameters() if p.requires_grad], lr=3e-4, weight_decay=0.01)
            q_model.train()
            for item in r4_items[:32]:
                u_prompt, code = _item_prompt_and_code(item, eval_harness)
                if "```" not in code:
                    code = f"```python\n{code.strip()}\n```"
                msgs = [
                    {"role": "user", "content": u_prompt},
                    {"role": "assistant", "content": code},
                ]
                full = q_tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False, enable_thinking=False)
                enc = q_tok(full, return_tensors="pt", truncation=True, max_length=1024).to("cuda")
                opt.zero_grad()
                loss = q_model(**enc, labels=enc["input_ids"]).loss
                loss.backward()
                torch.nn.utils.clip_grad_norm_(q_model.parameters(), 1.0)
                opt.step()
            q_model = q_model.merge_and_unload()

        # Evaluate Qwen3-8B arm on KernelBench L1/L2 (12), L2/L3 (8), MBPP (16), GSM8K (32)
        kb12 = eval_harness.eval_kernel_suite(q_model, q_tok, kb_suite, f"qwen3-{arm}-kb12", 1024)
        mbpp = eval_harness.eval_mbpp(q_model, q_tok, 16)
        gsm8k = eval_harness.eval_gsm8k(q_model, q_tok, 32)
        l2_details = []
        q_model.eval()
        for item in KERNELBENCH_L2L3_8:
            chat = q_tok.apply_chat_template(
                [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": item["prompt"]}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            enc = q_tok([chat], return_tensors="pt").to("cuda")
            with torch.no_grad():
                gen = q_model.generate(
                    **enc,
                    max_new_tokens=1024,
                    do_sample=False,
                    pad_token_id=q_tok.pad_token_id,
                    eos_token_id=q_tok.eos_token_id,
                )
            txt = q_tok.decode(gen[0][enc["input_ids"].shape[1] :], skip_special_tokens=True)
            v = _verify_custom_kernel(eval_harness.extract_code(txt), item)
            v["id"] = item["id"]
            l2_details.append(v)
        n_ok = sum(1 for d in l2_details if d["correct"])
        n_fast = sum(1 for d in l2_details if d["fast"])
        sps = [d["speedup"] for d in l2_details if d["correct"]]
        out[f"qwen3_{arm}"] = {
            "kb12": {k: v for k, v in kb12.items() if k != "details"},
            "kb_l2l3": {"correct": n_ok, "fast": n_fast, "total": len(l2_details), "mean_speedup": round(sum(sps) / len(sps), 3) if sps else 0.0},
            "mbpp": mbpp,
            "gsm8k": gsm8k,
        }
        del q_model
        torch.cuda.empty_cache()

    out["elapsed_min"] = round((time.perf_counter() - t0) / 60.0, 2)
    (RUN_DIR / "qwen3_and_kb_l2l3.json").write_text(json.dumps(out, indent=2))
    hf_vol.commit()
    return out


def _patch_nothink(tok):
    """Ensure every apply_chat_template call defaults enable_thinking=False for Qwen3."""
    orig = tok.apply_chat_template

    def _wrapped(*args, **kwargs):
        kwargs.setdefault("enable_thinking", False)
        return orig(*args, **kwargs)

    tok.apply_chat_template = _wrapped
    return tok


def _eval_qwen3_arm(model, tok, eval_harness, arena, fresh, kb_suite, tag: str) -> dict:
    """Evaluate a Qwen3 arm with enable_thinking=False on all 6 suites."""
    import torch

    ar = eval_harness.eval_kernel_suite(model, tok, arena, f"{tag}-arena", 1024)
    fr = eval_harness.eval_kernel_suite(model, tok, fresh, f"{tag}-fresh", 1024)
    kb12 = eval_harness.eval_kernel_suite(model, tok, kb_suite, f"{tag}-kb12", 1024)
    mbpp = eval_harness.eval_mbpp(model, tok, 16)
    gsm8k = eval_harness.eval_gsm8k(model, tok, 32)
    l2_details = []
    model.eval()
    # Batched generation (bs=4) for the 8 L2/L3 multi-op prompts
    chats = [
        tok.apply_chat_template(
            [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": item["prompt"]}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        for item in KERNELBENCH_L2L3_8
    ]
    gens = []
    for i in range(0, len(chats), 4):
        enc = tok(chats[i : i + 4], return_tensors="pt", padding=True).to("cuda")
        with torch.no_grad():
            out_ids = model.generate(
                **enc,
                max_new_tokens=1024,
                do_sample=False,
                pad_token_id=tok.pad_token_id,
                eos_token_id=tok.eos_token_id,
            )
        in_len = enc["input_ids"].shape[1]
        for row in out_ids:
            gens.append(tok.decode(row[in_len:], skip_special_tokens=True))
    for item, txt in zip(KERNELBENCH_L2L3_8, gens):
        v = _verify_custom_kernel(eval_harness.extract_code(txt), item)
        v["id"] = item["id"]
        l2_details.append(v)
    n_ok = sum(1 for d in l2_details if d["correct"])
    n_fast = sum(1 for d in l2_details if d["fast"])
    sps = [d["speedup"] for d in l2_details if d["correct"]]
    return {
        "arena": {k: v for k, v in ar.items() if k != "details"},
        "fresh": {k: v for k, v in fr.items() if k != "details"},
        "kb12": {k: v for k, v in kb12.items() if k != "details"},
        "kb_l2l3": {
            "correct": n_ok,
            "fast": n_fast,
            "total": len(l2_details),
            "mean_speedup": round(sum(sps) / len(sps), 3) if sps else 0.0,
        },
        "mbpp": mbpp,
        "gsm8k": gsm8k,
    }


@app.function(image=image, gpu="H200", timeout=2400, volumes={"/vol": hf_vol}, secrets=[hf_secret])
def capture_qwen3_nothink_basis_remote(model_id: str = "Qwen/Qwen3-8B") -> dict:
    """Capture <think>-excluded replay basis once + evaluate Qwen3-8B base (enable_thinking=False)."""
    sys.path.insert(0, "/root/ft_code")
    import eval_harness
    import nullspace_echelon as nse
    import torch
    from datasets import load_dataset
    from huggingface_hub import hf_hub_download
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.perf_counter()
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    tok = _patch_nothink(AutoTokenizer.from_pretrained(model_id, trust_remote_code=True))
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"

    arena = json.load(open(hf_hub_download(EVAL_REPO, "arena_heldout_12.json", repo_type="dataset")))
    fresh = json.load(open(hf_hub_download(EVAL_REPO, "fresh_unseen_8.json", repo_type="dataset")))
    kb_suite = json.loads(Path("/root/ft_code/kernelbench_eval_12.json").read_text())

    gsm_tr = list(load_dataset("openai/gsm8k", "main", split="train").select(range(20)))
    mbpp_tr = list(load_dataset("google-research-datasets/mbpp", "sanitized", split="train").select(range(20)))
    rep_texts = [
        tok.apply_chat_template(
            [
                {"role": "user", "content": f"Solve step by step and end with #### <number>.\n{r['question']}"},
                {"role": "assistant", "content": r["answer"]},
            ],
            tokenize=False,
            add_generation_prompt=False,
            enable_thinking=False,
        )
        for r in gsm_tr
    ] + [
        tok.apply_chat_template(
            [
                {"role": "user", "content": r["prompt"]},
                {"role": "assistant", "content": f"```python\n{r['code']}\n```"},
            ],
            tokenize=False,
            add_generation_prompt=False,
            enable_thinking=False,
        )
        for r in mbpp_tr
    ]

    model = AutoModelForCausalLM.from_pretrained(
        model_id, trust_remote_code=True, torch_dtype=torch.bfloat16, device_map="cuda"
    )
    base_metrics = _eval_qwen3_arm(model, tok, eval_harness, arena, fresh, kb_suite, "qwen3-nothink-base")

    lcfg = LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
    )
    peft_m = get_peft_model(model, lcfg)
    q_bases = _capture_replay_basis_from_texts(peft_m, tok, nse, rep_texts, max_rank=32)
    basis_path = RUN_DIR / "qwen3_nothink_basis_288.pt"
    torch.save(q_bases, basis_path)
    out = {
        "model_id": model_id,
        "basis_layers": len(q_bases),
        "basis_path": str(basis_path),
        "base": base_metrics,
        "elapsed_min": round((time.perf_counter() - t0) / 60.0, 2),
    }
    (RUN_DIR / "qwen3_nothink_base.json").write_text(json.dumps(out, indent=2))
    hf_vol.commit()
    return out


@app.function(image=image, gpu="H200", timeout=3600, volumes={"/vol": hf_vol}, secrets=[hf_secret])
def run_qwen3_nothink_seed_remote(seed: int, model_id: str = "Qwen/Qwen3-8B") -> dict:
    """Single-seed Qwen3-8B cross-architecture comparison with enable_thinking=False."""
    sys.path.insert(0, "/root/ft_code")
    import eval_harness
    import nullspace_echelon as nse
    import torch
    import torch.nn.functional as F
    from datasets import load_dataset
    from huggingface_hub import hf_hub_download
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.perf_counter()
    hf_vol.reload()
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    tok = _patch_nothink(AutoTokenizer.from_pretrained(model_id, trust_remote_code=True))
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"

    arena = json.load(open(hf_hub_download(EVAL_REPO, "arena_heldout_12.json", repo_type="dataset")))
    fresh = json.load(open(hf_hub_download(EVAL_REPO, "fresh_unseen_8.json", repo_type="dataset")))
    kb_suite = json.loads(Path("/root/ft_code/kernelbench_eval_12.json").read_text())

    # 1:1 mix of verified v1-v3 kernels + Round 4 clean-room attack kernels
    r4_items = [json.loads(line) for line in (R4_DIR / "verified_sft_v4.jsonl").read_text().splitlines() if line.strip()]
    v13_items = []
    for fname in ("sft_v1_train.jsonl", "sft_v2_train.jsonl", "sft_v3_train.jsonl"):
        try:
            p = hf_hub_download(DATA_REPO, fname, repo_type="dataset")
            v13_items.extend([json.loads(line) for line in Path(p).read_text().splitlines() if line.strip()])
        except Exception as exc:
            print(f"Skipping {fname}: {exc}", flush=True)
    rng = random.Random(seed)
    rng.shuffle(r4_items)
    rng.shuffle(v13_items)
    train_items = (r4_items[:20] + v13_items[:20]) if v13_items else r4_items[:40]
    rng.shuffle(train_items)

    gsm_tr = list(load_dataset("openai/gsm8k", "main", split="train").select(range(20)))
    mbpp_tr = list(load_dataset("google-research-datasets/mbpp", "sanitized", split="train").select(range(20)))
    rep_texts = [
        tok.apply_chat_template(
            [
                {"role": "user", "content": f"Solve step by step and end with #### <number>.\n{r['question']}"},
                {"role": "assistant", "content": r["answer"]},
            ],
            tokenize=False,
            add_generation_prompt=False,
            enable_thinking=False,
        )
        for r in gsm_tr
    ] + [
        tok.apply_chat_template(
            [
                {"role": "user", "content": r["prompt"]},
                {"role": "assistant", "content": f"```python\n{r['code']}\n```"},
            ],
            tokenize=False,
            add_generation_prompt=False,
            enable_thinking=False,
        )
        for r in mbpp_tr
    ]

    q_bases = torch.load(RUN_DIR / "qwen3_nothink_basis_288.pt", map_location="cpu", weights_only=True)
    seed_out = {"seed": seed, "train_items": len(train_items), "arms": {}}

    for arm in ("nullspace_echelon", "tuned_adamw_kl_replay", "plain_adamw"):
        torch.manual_seed(seed)
        random.seed(seed)
        base = AutoModelForCausalLM.from_pretrained(
            model_id, trust_remote_code=True, torch_dtype=torch.bfloat16, device_map="cuda"
        )
        lcfg = LoraConfig(
            r=16,
            lora_alpha=32,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
            lora_dropout=0.0,
            bias="none",
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(base, lcfg)
        if arm == "nullspace_echelon":
            opt, n_bound = _bind_nullspace_optimizer(model, nse, q_bases, lr=3e-4, rank=16)
        elif arm == "tuned_adamw_kl_replay":
            opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1.5e-4, weight_decay=0.01)
            n_bound = 0
        else:
            opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=3e-4, weight_decay=0.01)
            n_bound = 0

        model.train()
        step = 0
        for epoch in range(2):
            ep_items = list(train_items)
            random.Random(seed + epoch * 97).shuffle(ep_items)
            for item in ep_items:
                u_prompt, code = _item_prompt_and_code(item, eval_harness)
                if "```" not in code:
                    code = f"```python\n{code.strip()}\n```"
                full = tok.apply_chat_template(
                    [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": u_prompt},
                        {"role": "assistant", "content": code},
                    ],
                    tokenize=False,
                    add_generation_prompt=False,
                    enable_thinking=False,
                )
                enc = tok(full, return_tensors="pt", truncation=True, max_length=1024).to("cuda")
                opt.zero_grad()
                loss = model(**enc, labels=enc["input_ids"]).loss
                if arm == "tuned_adamw_kl_replay":
                    rep_enc = tok(
                        rep_texts[step % len(rep_texts)],
                        return_tensors="pt",
                        truncation=True,
                        max_length=512,
                    ).to("cuda")
                    rep_loss = model(**rep_enc, labels=rep_enc["input_ids"]).loss
                    with model.disable_adapter(), torch.no_grad():
                        ref_logits = model(**rep_enc).logits.detach()
                    cur_logits = model(**rep_enc).logits
                    kl = F.kl_div(
                        F.log_softmax(cur_logits.float(), dim=-1),
                        F.softmax(ref_logits.float(), dim=-1),
                        reduction="batchmean",
                    )
                    loss = loss + 0.5 * rep_loss + 0.05 * kl
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                step += 1

        merged = model.merge_and_unload()
        metrics = _eval_qwen3_arm(merged, tok, eval_harness, arena, fresh, kb_suite, f"qwen3-s{seed}-{arm}")
        metrics["bound_projections"] = n_bound
        seed_out["arms"][arm] = metrics
        del merged, model, base
        torch.cuda.empty_cache()

    seed_out["elapsed_min"] = round((time.perf_counter() - t0) / 60.0, 2)
    (RUN_DIR / f"qwen3_nothink_seed_{seed}.json").write_text(json.dumps(seed_out, indent=2))
    hf_vol.commit()
    return seed_out


@app.local_entrypoint()
def run_qwen3_3seed():
    """Run Qwen3-8B <think>-excluded 3-seed cross-architecture benchmark in parallel."""
    import statistics

    base_res = capture_qwen3_nothink_basis_remote.remote()
    print("QWEN3_BASE_DONE:", json.dumps(base_res["base"]), flush=True)
    seeds = [42, 137, 2026]
    handles = [run_qwen3_nothink_seed_remote.spawn(s) for s in seeds]
    print("SPAWNED 3 QWEN3 SEEDS:", [h.object_id for h in handles], flush=True)
    per_seed = [h.get() for h in handles]

    summary = {}
    for arm in ("nullspace_echelon", "tuned_adamw_kl_replay", "plain_adamw"):
        ar = [r["arms"][arm]["arena"]["correct"] for r in per_seed]
        fr = [r["arms"][arm]["fresh"]["correct"] for r in per_seed]
        kb12 = [r["arms"][arm]["kb12"]["correct"] for r in per_seed]
        l23 = [r["arms"][arm]["kb_l2l3"]["correct"] for r in per_seed]
        mb = [r["arms"][arm]["mbpp"]["pass_at_1"] for r in per_seed]
        gs = [r["arms"][arm]["gsm8k"]["accuracy"] for r in per_seed]
        summary[arm] = {
            "arena_correct_mean": round(statistics.mean(ar), 3),
            "arena_correct_std": round(statistics.pstdev(ar), 3),
            "arena_values": ar,
            "fresh_correct_mean": round(statistics.mean(fr), 3),
            "fresh_correct_std": round(statistics.pstdev(fr), 3),
            "fresh_values": fr,
            "kb12_correct_mean": round(statistics.mean(kb12), 3),
            "kb12_correct_std": round(statistics.pstdev(kb12), 3),
            "kb12_values": kb12,
            "kb_l2l3_correct_mean": round(statistics.mean(l23), 3),
            "kb_l2l3_values": l23,
            "mbpp_mean": round(statistics.mean(mb), 4),
            "mbpp_std": round(statistics.pstdev(mb), 4),
            "mbpp_values": mb,
            "gsm8k_mean": round(statistics.mean(gs), 4),
            "gsm8k_std": round(statistics.pstdev(gs), 4),
            "gsm8k_values": gs,
        }

    final = {"model_id": "Qwen/Qwen3-8B", "enable_thinking": False, "seeds": seeds, "base": base_res["base"], "summary": summary, "per_seed": per_seed}
    local_out = Path("competition/artifacts/frontier/qwen3_nothink_3seed.json")
    local_out.parent.mkdir(parents=True, exist_ok=True)
    local_out.write_text(json.dumps(final, indent=2))
    print("QWEN3_3SEED_DONE_JSON:" + json.dumps({"base": base_res["base"], "summary": summary}, indent=2), flush=True)


@app.function(image=image, gpu="H200", timeout=2400, volumes={"/vol": hf_vol}, secrets=[hf_secret])
def run_qwen3_nse_rms_seed_remote(seed: int, lr: float = 6e-3, model_id: str = "Qwen/Qwen3-8B") -> dict:
    """Single-seed Qwen3-8B NullSpaceEchelon with RMS-aligned polar LR + <think>-excluded basis."""
    sys.path.insert(0, "/root/ft_code")
    import eval_harness
    import nullspace_echelon as nse
    import torch
    from huggingface_hub import hf_hub_download
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.perf_counter()
    hf_vol.reload()
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    tok = _patch_nothink(AutoTokenizer.from_pretrained(model_id, trust_remote_code=True))
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"

    arena = json.load(open(hf_hub_download(EVAL_REPO, "arena_heldout_12.json", repo_type="dataset")))
    fresh = json.load(open(hf_hub_download(EVAL_REPO, "fresh_unseen_8.json", repo_type="dataset")))
    kb_suite = json.loads(Path("/root/ft_code/kernelbench_eval_12.json").read_text())

    r4_items = [json.loads(line) for line in (R4_DIR / "verified_sft_v4.jsonl").read_text().splitlines() if line.strip()]
    v13_items = []
    for fname in ("sft_v1_train.jsonl", "sft_v2_train.jsonl", "sft_v3_train.jsonl"):
        try:
            p = hf_hub_download(DATA_REPO, fname, repo_type="dataset")
            v13_items.extend([json.loads(line) for line in Path(p).read_text().splitlines() if line.strip()])
        except Exception as exc:
            print(f"Skipping {fname}: {exc}", flush=True)
    rng = random.Random(seed)
    rng.shuffle(r4_items)
    rng.shuffle(v13_items)
    train_items = (r4_items[:20] + v13_items[:20]) if v13_items else r4_items[:40]
    rng.shuffle(train_items)

    q_bases = torch.load(RUN_DIR / "qwen3_nothink_basis_288.pt", map_location="cpu", weights_only=True)
    torch.manual_seed(seed)
    random.seed(seed)
    base = AutoModelForCausalLM.from_pretrained(
        model_id, trust_remote_code=True, torch_dtype=torch.bfloat16, device_map="cuda"
    )
    lcfg = LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(base, lcfg)
    opt, n_bound = _bind_nullspace_optimizer(model, nse, q_bases, lr=lr, rank=16)

    model.train()
    losses = []
    for epoch in range(2):
        ep_items = list(train_items)
        random.Random(seed + epoch * 97).shuffle(ep_items)
        for idx, item in enumerate(ep_items):
            u_prompt, code = _item_prompt_and_code(item, eval_harness)
            if "```" not in code:
                code = f"```python\n{code.strip()}\n```"
            full = tok.apply_chat_template(
                [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": u_prompt},
                    {"role": "assistant", "content": code},
                ],
                tokenize=False,
                add_generation_prompt=False,
                enable_thinking=False,
            )
            enc = tok(full, return_tensors="pt", truncation=True, max_length=1024).to("cuda")
            opt.zero_grad()
            loss = model(**enc, labels=enc["input_ids"]).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(float(loss.item()))
            if (idx + 1) % 20 == 0:
                print(f"[qwen3-nse s{seed} lr={lr} ep={epoch}] step={len(losses)} loss={losses[-1]:.4f}", flush=True)

    merged = model.merge_and_unload()
    metrics = _eval_qwen3_arm(merged, tok, eval_harness, arena, fresh, kb_suite, f"qwen3-s{seed}-nse-lr{lr}")
    metrics["bound_projections"] = n_bound
    metrics["lr"] = lr
    metrics["loss_start"] = round(sum(losses[:5]) / 5, 4)
    metrics["loss_end"] = round(sum(losses[-5:]) / 5, 4)
    metrics["elapsed_min"] = round((time.perf_counter() - t0) / 60.0, 2)
    (RUN_DIR / f"qwen3_nothink_nse_lr{lr}_seed_{seed}.json").write_text(json.dumps({"seed": seed, "metrics": metrics}, indent=2))
    hf_vol.commit()
    return {"seed": seed, "metrics": metrics}


@app.local_entrypoint()
def run_qwen3_nse_3seed(lr: float = 6e-3):
    """Run only NullSpaceEchelon (RMS-aligned polar LR) across 3 parallel seeds and merge with cached baselines."""
    import statistics

    seeds = [42, 137, 2026]
    handles = [run_qwen3_nse_rms_seed_remote.spawn(s, lr=lr) for s in seeds]
    print("SPAWNED 3 QWEN3 NSE SEEDS:", [h.object_id for h in handles], "lr=", lr, flush=True)
    nse_res = [h.get() for h in handles]

    base = json.loads(Path("competition/artifacts/frontier/qwen3_nothink_base.json").read_text())["base"]
    cached = [json.loads(Path(f"competition/artifacts/frontier/qwen3_nothink_seed_{s}.json").read_text()) for s in seeds]
    for r, nse_r in zip(cached, nse_res):
        r["arms"]["nullspace_echelon_lr3e4_understep"] = r["arms"]["nullspace_echelon"]
        r["arms"]["nullspace_echelon"] = nse_r["metrics"]

    summary = {}
    for arm in ("nullspace_echelon", "tuned_adamw_kl_replay", "plain_adamw", "nullspace_echelon_lr3e4_understep"):
        ar = [r["arms"][arm]["arena"]["correct"] for r in cached]
        fr = [r["arms"][arm]["fresh"]["correct"] for r in cached]
        kb12 = [r["arms"][arm]["kb12"]["correct"] for r in cached]
        l23 = [r["arms"][arm]["kb_l2l3"]["correct"] for r in cached]
        mb = [r["arms"][arm]["mbpp"]["pass_at_1"] for r in cached]
        gs = [r["arms"][arm]["gsm8k"]["accuracy"] for r in cached]
        summary[arm] = {
            "arena_mean": round(statistics.mean(ar), 3),
            "arena_std": round(statistics.pstdev(ar), 3),
            "arena_values": ar,
            "fresh_mean": round(statistics.mean(fr), 3),
            "fresh_std": round(statistics.pstdev(fr), 3),
            "fresh_values": fr,
            "kb12_mean": round(statistics.mean(kb12), 3),
            "kb12_std": round(statistics.pstdev(kb12), 3),
            "kb12_values": kb12,
            "kb_l2l3_mean": round(statistics.mean(l23), 3),
            "kb_l2l3_values": l23,
            "mbpp_mean": round(statistics.mean(mb), 4),
            "mbpp_std": round(statistics.pstdev(mb), 4),
            "mbpp_values": mb,
            "gsm8k_mean": round(statistics.mean(gs), 4),
            "gsm8k_std": round(statistics.pstdev(gs), 4),
            "gsm8k_values": gs,
        }

    final = {"model_id": "Qwen/Qwen3-8B", "enable_thinking": False, "nse_lr": lr, "seeds": seeds, "base": base, "summary": summary, "per_seed": cached}
    out_p = Path("competition/artifacts/frontier/qwen3_nothink_3seed.json")
    out_p.write_text(json.dumps(final, indent=2))
    print("QWEN3_NSE_3SEED_DONE_JSON:" + json.dumps({"base": base, "summary": summary}, indent=2), flush=True)


@app.local_entrypoint()
def run_frontier_3():
    """Launch the 3 training/research H200 jobs concurrently."""
    h2 = run_rlvr_v4b_incremental_q_remote.spawn()
    h3 = run_3seed_tuned_baseline_remote.spawn()
    h4 = run_qwen3_transfer_and_kb_l2l3_remote.spawn()
    print("SPAWNED 3 FRONTIER H200 JOBS:", h2.object_id, h3.object_id, h4.object_id, flush=True)
    res = {
        "rlvr_v4b_incremental_q": h2.get(),
        "three_seed_tuned_baseline": h3.get(),
        "qwen3_transfer_and_kb_l2l3": h4.get(),
    }
    print("FRONTIER3_DONE_JSON:" + json.dumps(res, indent=2), flush=True)


@app.function(
    image=image,
    gpu="H200",
    timeout=3600,
    volumes={"/vol": hf_vol},
    secrets=[hf_secret],
)
def eval_oss_frontier_remote(model_id: str, enable_thinking: bool | None = None) -> dict:
    """Evaluate an open-source 32B frontier model 0-shot on all 4 kernel suites (40 kernels) on H200."""
    import sys
    import time

    import torch
    from huggingface_hub import hf_hub_download
    from transformers import AutoModelForCausalLM, AutoTokenizer

    sys.path.insert(0, "/root/ft_code")
    import eval_harness

    t0 = time.time()
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"

    model = AutoModelForCausalLM.from_pretrained(
        model_id, trust_remote_code=True, torch_dtype=torch.bfloat16, device_map="cuda"
    )
    model.eval()

    arena = json.loads(Path(hf_hub_download(EVAL_REPO, "arena_heldout_12.json", repo_type="dataset")).read_text())
    fresh = json.loads(Path(hf_hub_download(EVAL_REPO, "fresh_unseen_8.json", repo_type="dataset")).read_text())
    kb12 = json.loads(Path("/root/ft_code/kernelbench_eval_12.json").read_text())

    def _run_suite(suite: list[dict], tag: str, is_custom: bool = False) -> dict:
        details = []
        ok_n = fast_n = trunc_n = 0
        speedups = []
        bs = 4
        for start in range(0, len(suite), bs):
            batch = suite[start : start + bs]
            prompts = []
            for item in batch:
                if is_custom:
                    msgs = [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": item["prompt"]},
                    ]
                else:
                    msgs = [{"role": "user", "content": eval_harness.make_prompt(item)}]
                kw = {"tokenize": False, "add_generation_prompt": True}
                if enable_thinking is not None:
                    kw["enable_thinking"] = enable_thinking
                prompts.append(tok.apply_chat_template(msgs, **kw))
            inp = tok(prompts, return_tensors="pt", padding=True).to("cuda")
            in_len = inp["input_ids"].shape[1]
            with torch.no_grad():
                out = model.generate(
                    **inp,
                    max_new_tokens=1024,
                    do_sample=False,
                    pad_token_id=tok.pad_token_id,
                    eos_token_id=tok.eos_token_id,
                )
            for j, item in enumerate(batch):
                gen_ids = out[j][in_len:]
                n_tok = int((gen_ids != tok.pad_token_id).sum().item())
                if n_tok >= 1024:
                    trunc_n += 1
                raw = tok.decode(gen_ids, skip_special_tokens=True)
                code = eval_harness.extract_code(raw)
                if is_custom:
                    res = _verify_custom_kernel(code, item)
                else:
                    res = eval_harness.grade_kernel_subprocess(
                        item["ref_code"], item["inputs_code"], item.get("scales", [1.0, 10.0]), code
                    )
                if res["correct"]:
                    ok_n += 1
                    speedups.append(res["speedup"])
                    if res["speedup"] >= 1.05:
                        fast_n += 1
                item_id = item.get("id") or item.get("name") or f"item_{start + j}"
                err_s = str(res.get("error", ""))[:55]
                sp_v = float(res.get("speedup", 0.0) or 0.0)
                print(
                    f"  [{tag}] {item_id:30s} tok={n_tok:4d} ok={str(res['correct']):5s} "
                    f"sp={sp_v:.3f}x err={err_s}",
                    flush=True,
                )
                details.append({"id": item_id, "tokens": n_tok, **res})
        return {
            "total": len(suite),
            "correct": ok_n,
            "correct_rate": round(ok_n / max(1, len(suite)), 4),
            "fast_ge_1_05x": fast_n,
            "fast_rate": round(fast_n / max(1, len(suite)), 4),
            "mean_speedup_correct": round(sum(speedups) / len(speedups), 4) if speedups else 0.0,
            "truncated": trunc_n,
            "details": details,
        }

    short = model_id.split("/")[-1]
    res = {
        "model_id": model_id,
        "enable_thinking": enable_thinking,
        "arena": _run_suite(arena, f"{short}-arena"),
        "fresh": _run_suite(fresh, f"{short}-fresh"),
        "kb12": _run_suite(kb12, f"{short}-kb12"),
        "kb_l2l3": _run_suite(KERNELBENCH_L2L3_8, f"{short}-l2l3", is_custom=True),
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
    }
    slug = short.lower().replace(".", "_").replace("-", "_")
    (RUN_DIR / f"oss_frontier_{slug}.json").write_text(json.dumps(res, indent=2))
    hf_vol.commit()
    return res


@app.local_entrypoint()
def run_oss_frontier():
    """Evaluate Qwen2.5-Coder-32B-Instruct and Qwen3-32B (no-think) in parallel on H200."""
    specs = [
        ("Qwen/Qwen2.5-Coder-32B-Instruct", None),
        ("Qwen/Qwen3-32B", False),
    ]
    handles = [eval_oss_frontier_remote.spawn(m, enable_thinking=et) for m, et in specs]
    print("SPAWNED OSS FRONTIER H200 JOBS:", [h.object_id for h in handles], flush=True)
    results = [h.get() for h in handles]
    out_p = Path("competition/artifacts/frontier/oss_frontier_32b_h200.json")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps({"models": results}, indent=2))
    summary = {
        r["model_id"]: {
            k: {
                "correct": r[k]["correct"],
                "total": r[k]["total"],
                "fast_ge_1_05x": r[k]["fast_ge_1_05x"],
                "mean_speedup_correct": r[k]["mean_speedup_correct"],
                "truncated": r[k]["truncated"],
            }
            for k in ("arena", "fresh", "kb12", "kb_l2l3")
        }
        for r in results
    }
    print("OSS_FRONTIER_DONE_JSON:" + json.dumps(summary, indent=2), flush=True)


@app.local_entrypoint()
def run_all_parallel():
    """Launch all 4 Modal H200 jobs concurrently and collect summaries."""
    h1 = reproduce_public_notoken_remote.spawn()
    h2 = run_rlvr_v4b_incremental_q_remote.spawn()
    h3 = run_3seed_tuned_baseline_remote.spawn()
    h4 = run_qwen3_transfer_and_kb_l2l3_remote.spawn()
    print("SPAWNED 4 PARALLEL H200 JOBS:", h1.object_id, h2.object_id, h3.object_id, h4.object_id, flush=True)
    res = {
        "reproduce_public_notoken": h1.get(),
        "rlvr_v4b_incremental_q": h2.get(),
        "three_seed_tuned_baseline": h3.get(),
        "qwen3_transfer_and_kb_l2l3": h4.get(),
    }
    print("ALL_DONE_JSON:" + json.dumps(res, indent=2), flush=True)
