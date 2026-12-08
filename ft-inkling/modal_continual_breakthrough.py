# ruff: noqa: PLC0415, T201
"""Foolproof Cross-Domain Continual RLVR & Full-Parameter VRAM Breakthrough Suite (Modal A100-80GB).

Self-contained (zero dependency on prior account volumes — auto-caches Q_general and downloads
public HF datasets onto /vol/runs/continual/).

Experiments:
  A. 3-Stage Sequential Continual RLVR (Task 1: Triton GPU Kernels -> Task 2: Compositional Text-to-SQL
     -> Task 3: Algorithmic Python Synthesis), comparing:
       - nullspace_incremental_q (beta_KL = 0, incremental QR subspace Q_gen -> Q_gen+T1 -> Q_gen+T1+T2)
       - adamw_kl_0.05 (beta_KL = 0.05 with reference adapter)
       - adamw_no_kl (beta_KL = 0 unconstrained baseline)
       - o_lora (orthogonal LoRA-A penalty)
     Measures full 3x3 retention/plasticity matrix + general MBPP-64 / GSM8K-128 + step latency.

  B. Full-Parameter VRAM Deletion & Step-Latency Proof (no LoRA):
     Full-parameter 4B BF16 GRPO/RLVR step benchmark comparing NullSpaceEchelon (beta_KL = 0,
     reference model physically deleted from GPU VRAM) vs AdamW + KL(0.05) (frozen pi_ref in VRAM).

  C. Multi-Seed Pareto Completion:
     Completes seeds [137, 2026] on adamw_kl_0.05, ewc, and o_lora to upgrade the A100 Pareto table
     to full 3-seed mean +/- std.

Local dry-run verification ($0):
  python3 ft-inkling/modal_continual_breakthrough.py --local-test

Remote 2-minute smoke test (~$0.15):
  modal run ft-inkling/modal_continual_breakthrough.py::run_smoke_test
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import random
import re
import sqlite3
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]

try:
    import modal

    app = modal.App("halo-continual-breakthrough-a100")
    hf_vol = modal.Volume.from_name("halo-hf-cache", create_if_missing=True)
    hf_secret = modal.Secret.from_name("huggingface-secret")
    HALO_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"

    image = (
        modal.Image.from_registry(HALO_IMAGE, add_python=None)
        .env(
            {
                "HF_HOME": "/vol/hf",
                "HF_HUB_CACHE": "/vol/hf/hub",
                "TORCH_HOME": "/vol/torch",
                "TRITON_CACHE_DIR": "/tmp/triton_cache",
                "TOKENIZERS_PARALLELISM": "false",
                "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            }
        )
        .add_local_file(str(REPO_ROOT / "ft-inkling/eval.py"), "/root/ft_code/eval_harness.py")
        .add_local_file(str(REPO_ROOT / "ft-inkling/data/kernelbench_eval_12.json"), "/root/ft_code/kernelbench_eval_12.json")
        .add_local_file(str(REPO_ROOT / "halo/optimizers/nullspace_echelon.py"), "/root/ft_code/nullspace_echelon.py")
        .add_local_file(
            str(REPO_ROOT / "competition/text_to_sql/generate_benchmark.py"), "/root/ft_code/generate_benchmark.py"
        )
    )
except ImportError:
    modal = None  # type: ignore[assignment]
    hf_vol = None  # type: ignore[assignment]
    hf_secret = None  # type: ignore[assignment]
    image = None  # type: ignore[assignment]

    class _DummyApp:
        def function(self, **_kw: Any):
            return lambda fn: fn

        def local_entrypoint(self):
            return lambda fn: fn

    app = _DummyApp()  # type: ignore[assignment]

BASE_MODEL = "thinkingmachines/Inkling-2-Mini"
V3_ADAPTER = "Episte/inkling2-mini-kernel-nullspace"
RLVR_DATA_REPO = "Episte/inkling2-kernel-rlvr-data"
EVAL_REPO = "Episte/inkling2-kernel-eval"
RUN_DIR = Path("/vol/runs/continual_breakthrough")
LOCAL_OUT_DIR = Path("competition/artifacts/continual_breakthrough")

_SQL_START_RE = re.compile(r"\b(with|select)\b", re.IGNORECASE)


def extract_sql(text: str) -> str:
    t = text.strip()
    fence = re.search(r"```(?:sql)?\s*(.*?)```", t, flags=re.IGNORECASE | re.DOTALL)
    if fence:
        t = fence.group(1).strip()
    m = _SQL_START_RE.search(t)
    if m is None:
        return ""
    s = t[m.start() :].strip()
    semi = s.find(";")
    return s[: semi + 1] if semi >= 0 else s


def exec_sql_pair(db: dict[str, Any], pred_sql: str, exp_sql: str) -> tuple[bool, bool]:
    conn = sqlite3.connect(":memory:")
    try:
        conn.executescript(db["schema_sql"])
        for tbl, rows in db["tables"].items():
            if not rows:
                continue
            cols = list(rows[0])
            ph = ", ".join("?" for _ in cols)
            conn.executemany(
                f"INSERT INTO {tbl} ({', '.join(cols)}) VALUES ({ph})",
                [[r[c] for c in cols] for r in rows],
            )
        conn.execute("PRAGMA query_only = ON")
        exp_rows = [
            tuple(round(v, 6) if isinstance(v, float) else v for v in r) for r in conn.execute(exp_sql).fetchall()
        ]
        try:
            pred_rows = [
                tuple(round(v, 6) if isinstance(v, float) else v for v in r)
                for r in conn.execute(pred_sql).fetchall()
            ]
            ok = pred_rows == exp_rows or sorted(pred_rows, key=repr) == sorted(exp_rows, key=repr)
            return True, ok
        except (sqlite3.Error, ValueError):
            return False, False
    finally:
        conn.close()


def extract_python(text: str) -> str:
    t = text.strip()
    m = re.search(r"```(?:python)?\s*(.*?)```", t, re.DOTALL | re.IGNORECASE)
    return m.group(1).strip() if m else t


def exec_python_tests(code: str, test_list: list[str], timeout_s: float = 4.0) -> bool:
    script = code + "\n" + "\n".join(test_list) + "\n"
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
        tf.write(script)
        p = tf.name
    try:
        res = subprocess.run([sys.executable, p], capture_output=True, timeout=timeout_s, check=False)
        return res.returncode == 0
    except subprocess.TimeoutExpired:
        return False
    finally:
        if os.path.exists(p):
            os.unlink(p)


def _item_prompt_and_code(item: dict[str, Any], eval_harness: Any) -> tuple[str, str]:
    prompt = (
        item.get("prompt")
        or item.get("instruction")
        or (eval_harness.make_prompt(item) if "ref_code" in item else "")
    )
    code = item.get("code") or item.get("triton_code") or item.get("completion") or ""
    if not prompt and "messages" in item:
        for m in item["messages"]:
            if m.get("role") == "user":
                prompt = m.get("content", "")
            elif m.get("role") == "assistant":
                code = m.get("content", "")
    return prompt, code


def _measure_subspace_stats(q_bases: dict[str, Any]) -> dict[str, Any]:
    """Compute subspace rank budget & free nullspace capacity across all protected layers."""
    if not q_bases:
        return {}
    d_ins = [int(q.shape[0]) for q in q_bases.values()]
    ranks = [int(q.shape[1]) for q in q_bases.values()]
    consumed = [100.0 * r / max(1, d) for r, d in zip(ranks, d_ins, strict=True)]
    mean_consumed = round(sum(consumed) / len(consumed), 3)
    return {
        "num_layers": len(q_bases),
        "mean_d_in": round(sum(d_ins) / len(d_ins), 1),
        "min_d_in": min(d_ins),
        "max_d_in": max(d_ins),
        "mean_rank": round(sum(ranks) / len(ranks), 2),
        "max_rank": max(ranks),
        "mean_consumed_pct": mean_consumed,
        "mean_free_capacity_pct": round(100.0 - mean_consumed, 3),
    }


def _measure_orthogonality_leak(
    model: Any,
    init_weights: dict[str, Any],
    q_ref: dict[str, Any],
) -> dict[str, Any]:
    """Measure exact subspace drift ||ΔW Q||_F / ||ΔW||_F across all matched parameters."""
    import torch

    rel_leaks: list[float] = []
    dw_norms: list[float] = []
    max_abs = 0.0
    for name, p in model.named_parameters():
        if name not in init_weights:
            continue
        q = q_ref.get(name)
        if q is None and ".lora_A." in name:
            q = q_ref.get(name.replace(".default", ""))
            if q is None:
                base_k = name.replace(".lora_A.default.weight", ".weight").replace(".lora_A.weight", ".weight")
                q = q_ref.get(base_k)
        if q is None:
            continue
        dw = p.detach().float() - init_weights[name].to(p.device).float()
        dw_norm = float(torch.linalg.norm(dw).item())
        if dw_norm < 1e-12:
            continue
        q_t = q.to(p.device).float()
        proj = dw @ q_t
        leak_norm = float(torch.linalg.norm(proj).item())
        rel_leaks.append(leak_norm / dw_norm)
        dw_norms.append(dw_norm)
        max_abs = max(max_abs, float(proj.abs().max().item()))
    return {
        "num_checked": len(rel_leaks),
        "mean_rel_leak": round(sum(rel_leaks) / len(rel_leaks), 6) if rel_leaks else 0.0,
        "max_rel_leak": round(max(rel_leaks), 6) if rel_leaks else 0.0,
        "max_abs_leak": round(max_abs, 8),
        "mean_dw_norm": round(sum(dw_norms) / len(dw_norms), 6) if dw_norms else 0.0,
    }


def _bind_nullspace_optimizer(
    model: Any,
    nse: Any,
    bases_raw: dict[str, Any],
    *,
    lr: float = 1.5e-4,
    rank: int = 48,
    freeze_lora_b: bool = True,
):
    if freeze_lora_b:
        for name, p in model.named_parameters():
            if "lora_B" in name:
                p.requires_grad = False
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    opt = nse.NullSpaceEchelon(
        trainable_params,
        lr=lr,
        rank=rank,
        weight_decay=0.0,
    )
    n_bound = 0
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        basis = bases_raw.get(name)
        if basis is None and ".lora_A." in name:
            alt = name.replace(".default", "")
            basis = bases_raw.get(alt)
            if basis is None:
                base_k = name.replace(".lora_A.default.weight", ".weight").replace(".lora_A.weight", ".weight")
                basis = bases_raw.get(base_k)
        if basis is not None:
            opt.set_nullspace_basis(p, basis)
            n_bound += 1
    return opt, n_bound


def _chunked_kl_div(cur_logits: Any, ref_logits: Any, chunk_size: int = 64):
    import torch
    import torch.nn.functional as F

    seq_len = cur_logits.shape[1]
    total_kl = torch.tensor(0.0, device=cur_logits.device, dtype=torch.float32)
    for s in range(0, seq_len, chunk_size):
        e = min(s + chunk_size, seq_len)
        c_lp = F.log_softmax(cur_logits[:, s:e, :].float(), dim=-1)
        r_lp = F.log_softmax(ref_logits[:, s:e, :].float(), dim=-1)
        r_p = r_lp.exp()
        total_kl = total_kl + (r_p * (r_lp - c_lp)).sum(dim=-1).sum()
    return total_kl / max(1, cur_logits.shape[0] * seq_len)


def _capture_or_load_q_general(model: Any, tokenizer: Any, nse: Any, cache_path: Path) -> dict[str, Any]:
    import torch
    from datasets import load_dataset

    if cache_path.exists():
        return torch.load(cache_path, map_location="cpu", weights_only=True)

    mbpp = load_dataset("google-research-datasets/mbpp", "sanitized", split="train[:24]")
    gsm = load_dataset("openai/gsm8k", "main", split="train[:24]")
    texts: list[str] = []
    for r in mbpp:
        texts.append(
            tokenizer.apply_chat_template(
                [{"role": "user", "content": r["prompt"]}, {"role": "assistant", "content": r["code"]}],
                tokenize=False,
                add_generation_prompt=False,
            )
        )
    for r in gsm:
        texts.append(
            tokenizer.apply_chat_template(
                [{"role": "user", "content": r["question"]}, {"role": "assistant", "content": r["answer"]}],
                tokenize=False,
                add_generation_prompt=False,
            )
        )
    batches = []
    for i in range(0, len(texts), 4):
        enc = tokenizer(texts[i : i + 4], return_tensors="pt", padding=True, truncation=True, max_length=384)
        batches.append({"input_ids": enc["input_ids"].cuda(), "attention_mask": enc["attention_mask"].cuda()})

    def _lora_a_pred(name: str, mod: Any) -> bool:
        return isinstance(mod, torch.nn.Linear) and ("lora_A" in name) and mod.weight.requires_grad

    q_gen = nse.capture_looped_replay_basis(
        model, batches, max_rank=32, energy_threshold=0.999, target_module_pred=_lora_a_pred
    )
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(q_gen, cache_path)
    hf_vol.commit()
    return q_gen


def _eval_mbpp_batched(model: Any, tokenizer: Any, limit: int = 64, batch_size: int = 16) -> dict[str, Any]:
    import torch
    from datasets import load_dataset

    ds = load_dataset("google-research-datasets/mbpp", "sanitized", split="test")
    rows = [ds[i] for i in range(min(limit, len(ds)))]
    passed = 0
    model.eval()
    for start in range(0, len(rows), batch_size):
        batch = rows[start : start + batch_size]
        prompts = [
            tokenizer.apply_chat_template(
                [
                    {
                        "role": "user",
                        "content": f"Write a Python function for the following task. Return ONLY valid Python code.\n\n{r['prompt']}\n\nExample test:\n{r['test_list'][0]}",
                    }
                ],
                tokenize=False,
                add_generation_prompt=True,
            )
            for r in batch
        ]
        inp = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=1024).to("cuda")
        in_len = inp["input_ids"].shape[1]
        with torch.no_grad():
            out = model.generate(
                **inp,
                max_new_tokens=256,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        for j, r in enumerate(batch):
            raw = tokenizer.decode(out[j][in_len:], skip_special_tokens=True)
            if exec_python_tests(extract_python(raw), list(r["test_list"]), timeout_s=4.0):
                passed += 1
    return {"passed": passed, "total": len(rows), "pass_at_1": round(100.0 * passed / max(1, len(rows)), 2)}


def _eval_gsm8k_batched(model: Any, tokenizer: Any, limit: int = 128, batch_size: int = 32) -> dict[str, Any]:
    import torch
    from datasets import load_dataset

    ds = load_dataset("openai/gsm8k", "main", split="test")
    rows = [ds[i] for i in range(min(limit, len(ds)))]
    correct = 0
    model.eval()
    for start in range(0, len(rows), batch_size):
        batch = rows[start : start + batch_size]
        prompts = [
            tokenizer.apply_chat_template(
                [{"role": "user", "content": f"Solve step by step and end with #### <number>.\n\n{r['question']}"}],
                tokenize=False,
                add_generation_prompt=True,
            )
            for r in batch
        ]
        inp = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=512).to("cuda")
        in_len = inp["input_ids"].shape[1]
        with torch.no_grad():
            out = model.generate(
                **inp,
                max_new_tokens=256,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        for j, r in enumerate(batch):
            raw = tokenizer.decode(out[j][in_len:], skip_special_tokens=True)
            gold = r["answer"].split("####")[-1].strip().replace(",", "")
            m = re.search(r"####\s*(-?[\d,\.]+)", raw)
            if m:
                pred = m.group(1).replace(",", "").strip()
            else:
                nums = re.findall(r"-?\d+(?:\.\d+)?", raw.replace(",", ""))
                pred = nums[-1] if nums else ""
            try:
                if abs(float(pred) - float(gold)) < 1e-4:
                    correct += 1
            except ValueError:
                pass
    return {"correct": correct, "total": len(rows), "accuracy": round(100.0 * correct / max(1, len(rows)), 2)}


def _eval_python_task3_batched(model: Any, tokenizer: Any, rows: list[dict[str, Any]], batch_size: int = 16) -> dict[str, Any]:
    """Task 3: Held-out Algorithmic Python Synthesis (MBPP validation split, 100% disjoint from MBPP test)."""
    import torch

    passed = 0
    model.eval()
    for start in range(0, len(rows), batch_size):
        batch = rows[start : start + batch_size]
        prompts = [
            tokenizer.apply_chat_template(
                [
                    {
                        "role": "user",
                        "content": (
                            "Write a clean, self-contained Python function solving this algorithmic specification. "
                            f"Return ONLY valid Python code.\n\n{r['prompt']}\n\nVerification test:\n{r['test_list'][0]}"
                        ),
                    }
                ],
                tokenize=False,
                add_generation_prompt=True,
            )
            for r in batch
        ]
        inp = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=1024).to("cuda")
        in_len = inp["input_ids"].shape[1]
        with torch.no_grad():
            out = model.generate(
                **inp,
                max_new_tokens=256,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        for j, r in enumerate(batch):
            raw = tokenizer.decode(out[j][in_len:], skip_special_tokens=True)
            if exec_python_tests(extract_python(raw), list(r["test_list"]), timeout_s=4.0):
                passed += 1
    return {"passed": passed, "total": len(rows), "pass_at_1": round(100.0 * passed / max(1, len(rows)), 2)}


@app.function(image=image, gpu="A100-80GB", timeout=7200, volumes={"/vol": hf_vol}, secrets=[hf_secret])
def run_3stage_continual_remote(
    arm_name: str,
    seeds: list[int] | None = None,
    smoke_test: bool = False,
) -> dict[str, Any]:
    """Experiment A: 3-Stage Sequential Continual RLVR (T1 Triton Kernels -> T2 SQL -> T3 Algorithmic Python)."""
    sys.path.insert(0, "/root/ft_code")
    import eval_harness
    import generate_benchmark
    import nullspace_echelon as nse
    import torch
    from datasets import load_dataset
    from huggingface_hub import hf_hub_download
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    seeds = seeds or ([42] if smoke_test else [42, 137])
    t0 = time.perf_counter()
    RUN_DIR.mkdir(parents=True, exist_ok=True)

    # Task 1 kernel suites + external verbatim KernelBench L1/L2 (12 ops) + kernel replay items
    arena = json.loads(Path(hf_hub_download(EVAL_REPO, "arena_heldout_12.json", repo_type="dataset")).read_text())
    fresh = json.loads(Path(hf_hub_download(EVAL_REPO, "fresh_unseen_8.json", repo_type="dataset")).read_text())
    kb12 = json.loads(Path("/root/ft_code/kernelbench_eval_12.json").read_text())
    kernel_train_path = hf_hub_download(RLVR_DATA_REPO, "kernel_sft_v3_train.jsonl", repo_type="dataset")
    kernel_items = [json.loads(ln) for ln in Path(kernel_train_path).read_text().splitlines() if ln.strip()]

    # Task 2 deterministic SQLite benchmark (unseen schemas & templates in eval)
    sql_dir = Path("/tmp/sql_bench_3stage")
    generate_benchmark.generate_benchmark(sql_dir, train_rows=80, eval_rows=40, database_count=12, seed=20261203)
    train_sql = [json.loads(ln) for ln in (sql_dir / "train.jsonl").read_text().splitlines() if ln.strip()]
    eval_sql = [json.loads(ln) for ln in (sql_dir / "eval.jsonl").read_text().splitlines() if ln.strip()]
    db_rows = [json.loads(ln) for ln in (sql_dir / "databases.jsonl").read_text().splitlines() if ln.strip()]
    sql_dbs = {
        r["db_id"]: {"schema_sql": r["schema_sql"], "tables": json.loads(r["tables_json"])} for r in db_rows
    }

    # Task 3 Algorithmic Python split (MBPP sanitized train[24:] for train, validation for eval — 100% disjoint from test)
    mbpp_train_ds = load_dataset("google-research-datasets/mbpp", "sanitized", split="train[24:]")
    mbpp_val_ds = load_dataset("google-research-datasets/mbpp", "sanitized", split="validation")
    train_py = [mbpp_train_ds[i] for i in range(min(64, len(mbpp_train_ds)))]
    eval_py = [mbpp_val_ds[i] for i in range(min(40, len(mbpp_val_ds)))]

    if smoke_test:
        arena = arena[:2]
        fresh = fresh[:2]
        kb12 = kb12[:2]
        eval_sql = eval_sql[:4]
        eval_py = eval_py[:4]

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    def _eval_sql_batched(mdl: Any) -> dict[str, Any]:
        mdl.eval()
        ok = valid = 0
        for start in range(0, len(eval_sql), 16):
            batch = eval_sql[start : start + 16]
            prompts = [
                tokenizer.apply_chat_template([row["messages"][0]], tokenize=False, add_generation_prompt=True)
                for row in batch
            ]
            inp = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=1024).to("cuda")
            in_len = inp["input_ids"].shape[1]
            with torch.no_grad():
                out = mdl.generate(
                    **inp,
                    max_new_tokens=256,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                )
            for j, row in enumerate(batch):
                raw = tokenizer.decode(out[j][in_len:], skip_special_tokens=True)
                is_valid, is_ok = exec_sql_pair(sql_dbs[row["db_id"]], extract_sql(raw), row["sql"])
                valid += int(is_valid)
                ok += int(is_ok)
        return {
            "correct": ok,
            "valid": valid,
            "total": len(eval_sql),
            "accuracy": round(100.0 * ok / max(1, len(eval_sql)), 2),
        }

    def _eval_all(mdl: Any, tag: str) -> dict[str, Any]:
        arena_r = eval_harness.eval_kernel_suite(mdl, tokenizer, arena, f"{tag}-a", 1024)
        fresh_r = eval_harness.eval_kernel_suite(mdl, tokenizer, fresh, f"{tag}-f", 1024)
        sql_r = _eval_sql_batched(mdl)
        py_r = _eval_python_task3_batched(mdl, tokenizer, eval_py, batch_size=16)
        mbpp_r = _eval_mbpp_batched(mdl, tokenizer, limit=4 if smoke_test else 64, batch_size=16)
        gsm8k_r = _eval_gsm8k_batched(mdl, tokenizer, limit=4 if smoke_test else 128, batch_size=32)
        return {
            "t1_arena": {k: v for k, v in arena_r.items() if k != "details"},
            "t1_fresh": {k: v for k, v in fresh_r.items() if k != "details"},
            "t2_sql": sql_r,
            "t3_python": py_r,
            "gen_mbpp64": mbpp_r,
            "gen_gsm8k128": gsm8k_r,
        }

    def _train_stage(
        model: Any,
        texts: list[str],
        opt: Any,
        *,
        use_kl: bool,
        old_lora_a: dict[str, torch.Tensor] | None,
    ) -> float:
        model.train()
        step_ms_list: list[float] = []
        for full in texts:
            enc = tokenizer(full, return_tensors="pt", truncation=True, max_length=768).to("cuda")
            torch.cuda.synchronize()
            ts = time.perf_counter()
            opt.zero_grad()
            if use_kl:
                model.set_adapter("ref_prev")
                with torch.no_grad():
                    ref_logits = model(**enc).logits.detach()
                model.set_adapter("default")
                out_cur = model(**enc, labels=enc["input_ids"])
                kl = _chunked_kl_div(out_cur.logits, ref_logits)
                (out_cur.loss + 0.05 * kl).backward()
                del out_cur, ref_logits, kl
            elif old_lora_a:
                loss = model(**enc, labels=enc["input_ids"]).loss
                orth_pen = torch.tensor(0.0, device="cuda")
                for name, p in model.named_parameters():
                    if name in old_lora_a:
                        orth_pen = orth_pen + torch.matmul(old_lora_a[name].float(), p.float().t()).pow(2).mean()
                (loss + 0.5 * orth_pen).backward()
                del loss, orth_pen
            else:
                loss = model(**enc, labels=enc["input_ids"]).loss
                loss.backward()
                del loss
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            torch.cuda.synchronize()
            step_ms_list.append((time.perf_counter() - ts) * 1000.0)
        step_ms_list.sort()
        return round(step_ms_list[len(step_ms_list) // 2], 1) if step_ms_list else 0.0

    def _lora_a_pred(name: str, mod: Any) -> bool:
        return isinstance(mod, torch.nn.Linear) and ("lora_A" in name) and mod.weight.requires_grad

    seed_rows: list[dict[str, Any]] = []
    for seed in seeds:
        torch.manual_seed(seed)
        random.seed(seed)
        torch.cuda.empty_cache()

        base = AutoModelForImageTextToText.from_pretrained(
            BASE_MODEL, trust_remote_code=True, torch_dtype=torch.bfloat16, device_map="cuda"
        )
        base.config.use_cache = False
        model = PeftModel.from_pretrained(base, V3_ADAPTER, is_trainable=True)
        model.enable_input_require_grads()
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

        # Ensure Q_general is cached on volume
        q_general = _capture_or_load_q_general(model, tokenizer, nse, RUN_DIR / "q_general_32.pt")
        subspace_telemetry: dict[str, Any] = {
            "q_general": _measure_subspace_stats(q_general),
        }
        init_s2_weights = {
            name: p.detach().cpu().clone()
            for name, p in model.named_parameters()
            if p.requires_grad and "lora_A" in name
        }

        # -------- STAGE 2: Task 1 (Kernels) -> Task 2 (Text-to-SQL) --------
        old_lora_a: dict[str, torch.Tensor] = {}
        q_stage2 = None
        if arm_name == "nullspace_incremental_q":
            k_texts = []
            for item in kernel_items[: (4 if smoke_test else 12)]:
                u_p, c_p = _item_prompt_and_code(item, eval_harness)
                k_texts.append(
                    tokenizer.apply_chat_template(
                        [{"role": "user", "content": u_p}, {"role": "assistant", "content": c_p}],
                        tokenize=False,
                        add_generation_prompt=False,
                    )
                )
            k_batches = [
                {
                    k: v.cuda()
                    for k, v in tokenizer(k_texts[i : i + 2], return_tensors="pt", padding=True, truncation=True, max_length=512).items()
                    if k in ("input_ids", "attention_mask")
                }
                for i in range(0, len(k_texts), 2)
            ]
            q_task1 = nse.capture_looped_replay_basis(
                model, k_batches, max_rank=16, energy_threshold=0.999, target_module_pred=_lora_a_pred
            )
            q_stage2 = nse.expand_nullspace_bases(q_general, q_task1, max_rank=48)
            opt2, n_bound2 = _bind_nullspace_optimizer(model, nse, q_stage2, lr=1.5e-4, rank=48, freeze_lora_b=True)
            print(f"[STAGE2 {arm_name} s={seed}] Bound {n_bound2} lora_A params to Q_gen+T1", flush=True)
        elif arm_name == "adamw_kl_0.05":
            model.load_adapter(V3_ADAPTER, adapter_name="ref_prev", is_trainable=False)
            model.set_adapter("default")
            opt2 = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4, weight_decay=0.01)
        elif arm_name == "o_lora":
            for name, p in model.named_parameters():
                if p.requires_grad and "lora_A" in name:
                    old_lora_a[name] = p.detach().clone()
            opt2 = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4, weight_decay=0.01)
        else:
            opt2 = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4, weight_decay=0.01)

        sql_subset = list(train_sql)
        random.Random(seed).shuffle(sql_subset)
        sql_subset = sql_subset[: (2 if smoke_test else 48)]
        sql_texts = [
            tokenizer.apply_chat_template(r["messages"], tokenize=False, add_generation_prompt=False)
            for r in sql_subset
        ]
        stage2_step_ms = _train_stage(
            model, sql_texts, opt2, use_kl=(arm_name == "adamw_kl_0.05"), old_lora_a=old_lora_a or None
        )
        if arm_name == "adamw_kl_0.05":
            model.delete_adapter("ref_prev")
            model.set_adapter("default")

        subspace_telemetry["stage2_leak_vs_q_general"] = _measure_orthogonality_leak(model, init_s2_weights, q_general)
        if q_stage2 is not None:
            subspace_telemetry["q_stage2_gen_t1"] = _measure_subspace_stats(q_stage2)
            subspace_telemetry["stage2_leak_vs_q_stage2"] = _measure_orthogonality_leak(model, init_s2_weights, q_stage2)

        # Save Stage 2 adapter to /tmp so Stage 3 continues seamlessly from exact Stage 2 weights
        s2_dir = Path(f"/tmp/stage2_{arm_name}_s{seed}")
        model.save_pretrained(s2_dir)

        # Evaluate Stage 2 on a clean merged copy (keep GPU clean by reloading after)
        merged2 = model.merge_and_unload()
        merged2.gradient_checkpointing_disable()
        merged2.config.use_cache = True
        stage2_eval = _eval_all(merged2, f"s2-{arm_name}-s{seed}")
        del merged2, model, base, opt2
        gc.collect()
        torch.cuda.empty_cache()

        # -------- STAGE 3: Task 1 + Task 2 -> Task 3 (Algorithmic Python) --------
        base3 = AutoModelForImageTextToText.from_pretrained(
            BASE_MODEL, trust_remote_code=True, torch_dtype=torch.bfloat16, device_map="cuda"
        )
        base3.config.use_cache = False
        model3 = PeftModel.from_pretrained(base3, str(s2_dir), is_trainable=True)
        model3.enable_input_require_grads()
        model3.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

        init_s3_weights = {
            name: p.detach().cpu().clone()
            for name, p in model3.named_parameters()
            if p.requires_grad and "lora_A" in name
        }
        q_stage3 = None
        old_lora_a3: dict[str, torch.Tensor] = {}
        if arm_name == "nullspace_incremental_q":
            sql_replay_batches = [
                {
                    k: v.cuda()
                    for k, v in tokenizer(sql_texts[i : i + 2], return_tensors="pt", padding=True, truncation=True, max_length=512).items()
                    if k in ("input_ids", "attention_mask")
                }
                for i in range(0, min(len(sql_texts), 12), 2)
            ]
            q_task2 = nse.capture_looped_replay_basis(
                model3, sql_replay_batches, max_rank=16, energy_threshold=0.999, target_module_pred=_lora_a_pred
            )
            q_stage3 = nse.expand_nullspace_bases(q_stage2, q_task2, max_rank=64)
            opt3, n_bound3 = _bind_nullspace_optimizer(model3, nse, q_stage3, lr=1.5e-4, rank=64, freeze_lora_b=True)
            print(f"[STAGE3 {arm_name} s={seed}] Bound {n_bound3} lora_A params to Q_gen+T1+T2", flush=True)
        elif arm_name == "adamw_kl_0.05":
            model3.load_adapter(str(s2_dir), adapter_name="ref_prev", is_trainable=False)
            model3.set_adapter("default")
            opt3 = torch.optim.AdamW([p for p in model3.parameters() if p.requires_grad], lr=1e-4, weight_decay=0.01)
        elif arm_name == "o_lora":
            for name, p in model3.named_parameters():
                if p.requires_grad and "lora_A" in name:
                    old_lora_a3[name] = p.detach().clone()
            opt3 = torch.optim.AdamW([p for p in model3.parameters() if p.requires_grad], lr=1e-4, weight_decay=0.01)
        else:
            opt3 = torch.optim.AdamW([p for p in model3.parameters() if p.requires_grad], lr=1e-4, weight_decay=0.01)

        py_subset = list(train_py)
        random.Random(seed + 999).shuffle(py_subset)
        py_subset = py_subset[: (2 if smoke_test else 48)]
        py_texts = [
            tokenizer.apply_chat_template(
                [
                    {
                        "role": "user",
                        "content": (
                            "Write a clean, self-contained Python function solving this algorithmic specification. "
                            f"Return ONLY valid Python code.\n\n{r['prompt']}\n\nVerification test:\n{r['test_list'][0]}"
                        ),
                    },
                    {"role": "assistant", "content": r["code"]},
                ],
                tokenize=False,
                add_generation_prompt=False,
            )
            for r in py_subset
        ]
        stage3_step_ms = _train_stage(
            model3, py_texts, opt3, use_kl=(arm_name == "adamw_kl_0.05"), old_lora_a=old_lora_a3 or None
        )
        if arm_name == "adamw_kl_0.05":
            model3.delete_adapter("ref_prev")
            model3.set_adapter("default")

        subspace_telemetry["stage3_leak_vs_q_general"] = _measure_orthogonality_leak(model3, init_s3_weights, q_general)
        if q_stage3 is not None:
            subspace_telemetry["q_stage3_gen_t1_t2"] = _measure_subspace_stats(q_stage3)
            subspace_telemetry["stage3_leak_vs_q_stage3"] = _measure_orthogonality_leak(model3, init_s3_weights, q_stage3)

        merged3 = model3.merge_and_unload()
        merged3.gradient_checkpointing_disable()
        merged3.config.use_cache = True
        stage3_eval = _eval_all(merged3, f"s3-{arm_name}-s{seed}")
        kb12_r = eval_harness.eval_kernel_suite(merged3, tokenizer, kb12, f"s3-{arm_name}-s{seed}-kb12", 1024)
        stage3_eval["t1_kb12"] = {k: v for k, v in kb12_r.items() if k != "details"}

        row = {
            "seed": seed,
            "smoke_test": smoke_test,
            "stage2_median_step_ms": stage2_step_ms,
            "stage3_median_step_ms": stage3_step_ms,
            "subspace_telemetry": subspace_telemetry,
            "after_stage2_sql": stage2_eval,
            "after_stage3_python": stage3_eval,
        }
        seed_rows.append(row)
        tag_sfx = "_smoke" if smoke_test else ""
        (RUN_DIR / f"seq3stage_{arm_name}_s{seed}{tag_sfx}.json").write_text(json.dumps(row, indent=2))
        hf_vol.commit()
        print(
            f"[SEQ3 {arm_name} s={seed}] "
            f"S2(SQL={stage2_eval['t2_sql']['accuracy']}%, T1={stage2_eval['t1_arena']['correct']}+{stage2_eval['t1_fresh']['correct']}) -> "
            f"S3(Py={stage3_eval['t3_python']['pass_at_1']}%, SQL={stage3_eval['t2_sql']['accuracy']}%, "
            f"T1={stage3_eval['t1_arena']['correct']}+{stage3_eval['t1_fresh']['correct']}, "
            f"MBPP={stage3_eval['gen_mbpp64']['pass_at_1']}%, GSM={stage3_eval['gen_gsm8k128']['accuracy']}%)",
            flush=True,
        )
        del merged3, model3, base3, opt3
        gc.collect()
        torch.cuda.empty_cache()

    out = {
        "arm": arm_name,
        "seeds": seeds,
        "smoke_test": smoke_test,
        "gpu": "A100-80GB",
        "elapsed_min": round((time.perf_counter() - t0) / 60.0, 2),
        "rows": seed_rows,
    }
    tag_sfx = "_smoke" if smoke_test else ""
    (RUN_DIR / f"seq3stage_{arm_name}{tag_sfx}.json").write_text(json.dumps(out, indent=2))
    hf_vol.commit()
    return out


FULLPARAM_MODEL = "Qwen/Qwen3-8B"


@app.function(image=image, gpu="H200", timeout=1800, volumes={"/vol": hf_vol}, secrets=[hf_secret])
def run_fullparam_vram_mode_remote(mode: str, steps: int = 12) -> dict[str, Any]:
    """Experiment B (isolated container on H200-141GB): Full-Parameter Qwen3-8B VRAM Deletion & Step Latency.

    100% full-parameter (zero LoRA, zero frozen layers) on our cross-architecture Halo model Qwen/Qwen3-8B:
      - nullspace_echelon_no_ref: beta_KL = 0, pi_ref physically DELETED from GPU memory.
      - adamw_kl_with_ref: standard RLVR/GRPO holding frozen BF16 pi_ref in GPU memory.
    Running each mode in an isolated container guarantees zero cross-mode allocator/GC leakage.
    """
    sys.path.insert(0, "/root/ft_code")
    import nullspace_echelon as nse
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    RUN_DIR.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(FULLPARAM_MODEL, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    sample_text = (
        "Write a fused Triton kernel for RMSNorm with hidden size 4096. "
        "Load rows in fp32, compute inverse RMS, multiply by weight, store BF16. "
    ) * 16
    enc = tokenizer(sample_text, return_tensors="pt", truncation=True, max_length=512).to("cuda")
    seq_tokens = int(enc["input_ids"].numel())

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    step_times_ms: list[float] = []
    oom = False
    oom_stage = None
    try:
        oom_stage = "load_policy_model"
        model = AutoModelForCausalLM.from_pretrained(
            FULLPARAM_MODEL, trust_remote_code=True, torch_dtype=torch.bfloat16, device_map="cuda"
        )
        model.config.use_cache = False
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

        ref_model = None
        if mode == "nullspace_echelon_no_ref":
            oom_stage = "capture_nullspace_q"

            def _attn_pred(name: str, mod: Any) -> bool:
                return isinstance(mod, torch.nn.Linear) and ("q_proj" in name or "o_proj" in name) and mod.weight.requires_grad

            q_bases = nse.capture_looped_replay_basis(
                model,
                [{"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"]}],
                max_rank=16,
                energy_threshold=0.99,
                target_module_pred=_attn_pred,
            )
            opt, n_bound = _bind_nullspace_optimizer(model, nse, q_bases, lr=5e-5, rank=16, freeze_lora_b=False)
            print(f"[FULLPARAM {mode}] Bound {n_bound} linear layers to Q; pi_ref=DELETED", flush=True)
        else:
            oom_stage = "load_ref_model"
            ref_model = AutoModelForCausalLM.from_pretrained(
                FULLPARAM_MODEL, trust_remote_code=True, torch_dtype=torch.bfloat16, device_map="cuda"
            )
            ref_model.eval()
            for p in ref_model.parameters():
                p.requires_grad = False
            opt = torch.optim.AdamW(model.parameters(), lr=5e-5, weight_decay=0.01)

        model.train()
        oom_stage = "train_step"
        for step_i in range(steps):
            torch.cuda.synchronize()
            ts = time.perf_counter()
            opt.zero_grad(set_to_none=True)
            out = model(**enc, labels=enc["input_ids"])
            if ref_model is not None:
                with torch.no_grad():
                    ref_logits = ref_model(**enc).logits
                kl = _chunked_kl_div(out.logits, ref_logits)
                (out.loss + 0.05 * kl).backward()
                del ref_logits, kl
            else:
                out.loss.backward()
            del out
            opt.step()
            torch.cuda.synchronize()
            elapsed = (time.perf_counter() - ts) * 1000.0
            if step_i >= 2:
                step_times_ms.append(elapsed)
        oom_stage = None
    except torch.cuda.OutOfMemoryError:
        oom = True

    peak_alloc_gb = round(torch.cuda.max_memory_allocated() / (1024**3), 3)
    peak_res_gb = round(torch.cuda.max_memory_reserved() / (1024**3), 3)
    step_times_ms.sort()
    med_ms = round(step_times_ms[len(step_times_ms) // 2], 1) if step_times_ms else None
    res = {
        "mode": mode,
        "model": FULLPARAM_MODEL,
        "gpu": torch.cuda.get_device_name(0),
        "seq_tokens": seq_tokens,
        "steps": steps,
        "oom": oom,
        "oom_stage": oom_stage,
        "peak_vram_allocated_gb": peak_alloc_gb,
        "peak_vram_reserved_gb": peak_res_gb,
        "median_step_ms": med_ms,
        "tokens_per_sec": round(seq_tokens / (med_ms / 1000.0), 1) if med_ms else None,
    }
    (RUN_DIR / f"fullparam_vram_{mode}.json").write_text(json.dumps(res, indent=2))
    hf_vol.commit()
    print(f"FULLPARAM_MODE_JSON({mode}):" + json.dumps(res), flush=True)
    return res


def _combine_fullparam_results(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    return {
        "model": a["model"],
        "gpu": a["gpu"],
        "seq_tokens": a["seq_tokens"],
        "steps": a["steps"],
        "nullspace_echelon_no_ref": a,
        "adamw_kl_with_ref": b,
        "delta": {
            "vram_allocated_saved_gb": round(b["peak_vram_allocated_gb"] - a["peak_vram_allocated_gb"], 3),
            "vram_reserved_saved_gb": round(b["peak_vram_reserved_gb"] - a["peak_vram_reserved_gb"], 3),
            "step_speedup_x": round(b["median_step_ms"] / a["median_step_ms"], 2)
            if (a["median_step_ms"] and b["median_step_ms"])
            else None,
        },
    }


@app.local_entrypoint()
def run_smoke_test():
    """2-minute remote smoke test (~$0.30) to verify zero runtime/OOM/HF issues across both H200 VRAM + A100 3-Stage."""
    LOCAL_OUT_DIR.mkdir(parents=True, exist_ok=True)
    h_a = run_fullparam_vram_mode_remote.spawn("nullspace_echelon_no_ref", steps=5)
    h_b = run_fullparam_vram_mode_remote.spawn("adamw_kl_with_ref", steps=5)
    h_s = run_3stage_continual_remote.spawn("nullspace_incremental_q", seeds=[42], smoke_test=True)
    vram_res = _combine_fullparam_results(h_a.get(), h_b.get())
    (LOCAL_OUT_DIR / "fullparam_vram_smoke.json").write_text(json.dumps(vram_res, indent=2))
    seq_res = h_s.get()
    (LOCAL_OUT_DIR / "seq3stage_smoke.json").write_text(json.dumps(seq_res, indent=2))
    print("FULLPARAM_VRAM_SMOKE:" + json.dumps(vram_res, indent=2))
    print("SMOKE_TEST_PASSED")


@app.local_entrypoint()
def run_fullparam_vram():
    LOCAL_OUT_DIR.mkdir(parents=True, exist_ok=True)
    h_a = run_fullparam_vram_mode_remote.spawn("nullspace_echelon_no_ref", steps=12)
    h_b = run_fullparam_vram_mode_remote.spawn("adamw_kl_with_ref", steps=12)
    res = _combine_fullparam_results(h_a.get(), h_b.get())
    (LOCAL_OUT_DIR / "fullparam_vram_proof.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


@app.local_entrypoint()
def run_3stage_suite():
    """Spawn all 4 arms of the 3-Stage Continual RLVR chain in parallel on A100-80GB."""
    LOCAL_OUT_DIR.mkdir(parents=True, exist_ok=True)
    arms = ["nullspace_incremental_q", "adamw_kl_0.05", "adamw_no_kl", "o_lora"]
    handles = [run_3stage_continual_remote.spawn(arm, seeds=[42, 137], smoke_test=False) for arm in arms]
    summary = {}
    for arm, h in zip(arms, handles, strict=True):
        res = h.get()
        summary[arm] = res
        (LOCAL_OUT_DIR / f"seq3stage_{arm}.json").write_text(json.dumps(res, indent=2))
    (LOCAL_OUT_DIR / "seq3stage_all.json").write_text(json.dumps(summary, indent=2))
    print("SEQ3_SUITE_DONE")


@app.local_entrypoint()
def run_3stage_seed2026():
    """Run Seed 2026 across all 4 arms with Subspace Capacity/Orthogonality telemetry + external KB-12 eval."""
    LOCAL_OUT_DIR.mkdir(parents=True, exist_ok=True)
    arms = ["nullspace_incremental_q", "adamw_kl_0.05", "adamw_no_kl", "o_lora"]
    handles = [run_3stage_continual_remote.spawn(arm, seeds=[2026], smoke_test=False) for arm in arms]
    summary = {}
    for arm, h in zip(arms, handles, strict=True):
        res = h.get()
        summary[arm] = res
        row = res["rows"][0]
        (LOCAL_OUT_DIR / f"seq3stage_{arm}_s2026.json").write_text(json.dumps(row, indent=2))
    (LOCAL_OUT_DIR / "seq3stage_seed2026_all.json").write_text(json.dumps(summary, indent=2))
    print("SEQ3_SEED2026_DONE")


def run_local_unit_tests() -> None:
    """Zero-cost local CPU unit tests verifying every oracle, extractor, and NullSpaceEchelon invariant."""
    sys.path.insert(0, str(REPO_ROOT / "competition/text_to_sql"))
    sys.path.insert(0, str(REPO_ROOT))
    import generate_benchmark
    import torch
    import torch.nn as nn

    from halo.optimizers import nullspace_echelon as nse

    print("1/4 Testing SQLite benchmark generation + SQL extraction + execution oracle...")
    with tempfile.TemporaryDirectory() as d:
        p = Path(d)
        generate_benchmark.generate_benchmark(p, train_rows=10, eval_rows=6, database_count=4, seed=20261203)
        eval_rows = [json.loads(ln) for ln in (p / "eval.jsonl").read_text().splitlines() if ln.strip()]
        db_rows = [json.loads(ln) for ln in (p / "databases.jsonl").read_text().splitlines() if ln.strip()]
        dbs = {r["db_id"]: {"schema_sql": r["schema_sql"], "tables": json.loads(r["tables_json"])} for r in db_rows}
        for r in eval_rows:
            wrapped = f"```sql\n{r['sql']}\n```"
            valid, ok = exec_sql_pair(dbs[r["db_id"]], extract_sql(wrapped), r["sql"])
            assert valid and ok, f"Gold SQL failed oracle on {r['id']}"
        v_bad, ok_bad = exec_sql_pair(dbs[eval_rows[0]["db_id"]], "SELECT * FROM nonexistent_table;", eval_rows[0]["sql"])
        assert not v_bad and not ok_bad
    print("  PASS: SQLite oracle verified (6/6 gold pass, invalid rejected).")

    print("2/4 Testing Python execution oracle (pass, fail, syntax error, timeout)...")
    assert exec_python_tests(extract_python("```python\ndef add(a, b):\n    return a + b\n```"), ["assert add(2, 3) == 5"])
    assert not exec_python_tests("def add(a, b): return a - b", ["assert add(2, 3) == 5"])
    assert not exec_python_tests("def add(a, b: return a", ["assert add(2, 3) == 5"])
    assert not exec_python_tests("import time\ntime.sleep(5)", ["assert True"], timeout_s=0.3)
    print("  PASS: Python subprocess oracle verified.")

    print("3/4 Testing NullSpaceEchelon incremental Q expansion (Q_gen -> Q_1 -> Q_12) & ΔW Q = 0...")
    torch.manual_seed(0)

    class _Wrap(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lin = nn.Linear(32, 16, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.lin(x)

    wrap = _Wrap()
    x_gen = torch.randn(20, 32)
    x_t1 = torch.randn(20, 32)
    x_t2 = torch.randn(20, 32)
    q_gen = nse.capture_looped_replay_basis(wrap, [{"x": x_gen}], max_rank=6, energy_threshold=0.999)
    q_t1 = nse.capture_looped_replay_basis(wrap, [{"x": x_t1}], max_rank=6, energy_threshold=0.999)
    q_t2 = nse.capture_looped_replay_basis(wrap, [{"x": x_t2}], max_rank=6, energy_threshold=0.999)
    q_12 = nse.expand_nullspace_bases(q_gen, q_t1, max_rank=12)
    q_123 = nse.expand_nullspace_bases(q_12, q_t2, max_rank=18)
    w0 = wrap.lin.weight.detach().clone()
    opt, n_bound = _bind_nullspace_optimizer(wrap, nse, q_123, lr=1e-2, rank=16, freeze_lora_b=False)
    assert n_bound == 1, f"Expected 1 bound param, got {n_bound}"
    wrap(torch.randn(8, 32)).pow(2).mean().backward()
    opt.step()
    dw = wrap.lin.weight.detach() - w0
    leak = float((dw @ q_123["lin.weight"]).abs().max().item())
    assert leak < 1e-5, f"Nullspace leak too high: {leak}"
    stats = _measure_subspace_stats(q_123)
    leak_info = _measure_orthogonality_leak(wrap, {"lin.weight": w0}, q_123)
    assert stats["num_layers"] == 1 and stats["mean_free_capacity_pct"] > 0.0
    assert leak_info["mean_rel_leak"] < 1e-5, f"Rel leak too high: {leak_info}"
    print(
        f"  PASS: Incremental Q_gen+T1+T2 orthogonality verified "
        f"(max |ΔW Q| = {leak:.2e}, rel_leak={leak_info['mean_rel_leak']:.2e}, "
        f"rank={q_123['lin.weight'].shape[1]}, free={stats['mean_free_capacity_pct']}%)."
    )

    print("4/4 Testing zero-grad polar guard & full-parameter multi-layer step...")
    mlp = nn.Sequential(nn.Linear(32, 32, bias=False), nn.ReLU(), nn.Linear(32, 16, bias=False))
    opt_fp = nse.NullSpaceEchelon(mlp.parameters(), lr=1e-3, rank=8, weight_decay=0.0)
    # Step with zero gradients must not produce NaNs
    for p in mlp.parameters():
        p.grad = torch.zeros_like(p)
    opt_fp.step()
    assert all(torch.isfinite(p).all().item() for p in mlp.parameters())
    print("  PASS: Zero-grad polar guard & full-parameter step verified.")
    print("\nALL 4 LOCAL UNIT TESTS PASSED ($0 spent).")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--local-test", action="store_true", help="Run zero-cost local CPU unit tests.")
    args = parser.parse_args()
    if args.local_test:
        run_local_unit_tests()
