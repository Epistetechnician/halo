"""End-to-end Modal H200 pipeline for ft-inkling Round 4 (NullSpaceEchelon Continual RL).

Usage (from halo-private repo root):
    export MODAL_IMAGE_BUILDER_VERSION=2025.06
    modal run ft-inkling/modal_pipeline.py::verify_attack_data --input-path ft-inkling/data/round4_candidates.jsonl
    modal run ft-inkling/modal_pipeline.py::run_sft_v4 --epochs 2 --lr 4e-4
    modal run ft-inkling/modal_pipeline.py::run_grpo_v4 --steps 12 --lr 1.5e-3
    modal run ft-inkling/modal_pipeline.py::eval_kernelbench --suite-path ft-inkling/data/kernelbench_eval_12.json
    modal run ft-inkling/modal_pipeline.py::verify_frontier --input-path ft-inkling/data/frontier_outputs.jsonl
    modal run ft-inkling/modal_pipeline.py::publish_hf
    modal run ft-inkling/modal_pipeline.py::reproduce_canonical
"""
# ruff: noqa: PLC0415, T201, B905, B023, SIM115, E741
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import modal

APP_NAME = "halo-ft-inkling-round4"
HALO_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
MODEL_ID = "thinkingmachines/Inkling-2-Mini"
BASE_ADAPTER_ID = "Episte/inkling2-mini-kernel-nullspace"
EVAL_DATA_ID = "Episte/inkling2-kernel-eval"
RUN_DIR = Path("/vol/runs/round4")

REPO_ROOT = Path(__file__).resolve().parent.parent

app = modal.App(APP_NAME)
hf_vol = modal.Volume.from_name("halo-hf-cache", create_if_missing=True)
hf_secret = modal.Secret.from_name("huggingface-secret")

image = (
    modal.Image.from_registry(HALO_IMAGE)
    .entrypoint([])
    .env(
        {
            "HF_HOME": "/vol/hf",
            "HF_DATASETS_CACHE": "/vol/hf/datasets",
            "TOKENIZERS_PARALLELISM": "false",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "PYTHONPATH": "/root/ft_code:/workspace",
        }
    )
    .add_local_file(
        str(REPO_ROOT / "halo" / "optimizers" / "nullspace_echelon.py"),
        remote_path="/root/ft_code/nullspace_echelon.py",
    )
    .add_local_file(
        str(REPO_ROOT / "halo" / "optimizers" / "nullspace_echelon.py"),
        remote_path="/workspace/halo/optimizers/nullspace_echelon.py",
    )
    .add_local_file(
        str(REPO_ROOT / "halo" / "optimizers" / "registry.py"),
        remote_path="/workspace/halo/optimizers/registry.py",
    )
    .add_local_file(
        str(REPO_ROOT / "examples" / "sft" / "inkling2" / "inkling2-mini-1gpu-lora-kernel-nullspace-echelon.yaml"),
        remote_path="/workspace/examples/sft/inkling2/inkling2-mini-1gpu-lora-kernel-nullspace-echelon.yaml",
    )
    .add_local_file(
        str(REPO_ROOT / "tests" / "cpu" / "optimizers" / "test_nullspace_echelon_wiring.py"),
        remote_path="/workspace/tests/cpu/optimizers/test_nullspace_echelon_wiring.py",
    )
    .add_local_file(
        str(REPO_ROOT / "ft-inkling" / "eval.py"),
        remote_path="/root/ft_code/eval_harness.py",
    )
)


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


def _bind_looped_nullspace(model, tokenizer, nse, lr: float, rank: int = 32):
    from datasets import load_dataset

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
    import torch

    basis_cache = RUN_DIR / "replay_bases_240.pt"
    if basis_cache.exists():
        t_q = time.perf_counter()
        replay_bases = torch.load(str(basis_cache), map_location="cuda")
        print(f"Loaded {len(replay_bases)} cached looped replay bases in {time.perf_counter() - t_q:.1f}s", flush=True)
    else:
        replay_batches = []
        for i in range(0, len(replay_texts), 2):
            enc = tokenizer(replay_texts[i : i + 2], return_tensors="pt", padding=True, truncation=True, max_length=512)
            replay_batches.append({"input_ids": enc["input_ids"].cuda(), "attention_mask": enc["attention_mask"].cuda()})

        t_q = time.perf_counter()
        replay_bases = nse.capture_looped_replay_basis(model, replay_batches, max_rank=64, energy_threshold=0.999)
        print(f"Captured {len(replay_bases)} looped replay bases in {time.perf_counter() - t_q:.1f}s", flush=True)
        RUN_DIR.mkdir(parents=True, exist_ok=True)
        torch.save({k: v.cpu() for k, v in replay_bases.items()}, str(basis_cache))
        hf_vol.commit()

    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = nse.NullSpaceEchelon(trainable, lr=lr, weight_decay=0.0, rank=rank)
    norm_bases = {k.replace("base_model.model.", ""): v for k, v in replay_bases.items()}
    param_to_name = {id(p): n for n, p in model.named_parameters() if p.requires_grad}
    bound = 0
    for p in trainable:
        pname = param_to_name[id(p)]
        q_mat = None
        for key, table in (
            (pname, replay_bases),
            (pname.replace("base_model.model.", ""), norm_bases),
            (pname.rsplit(".", 1)[0], replay_bases),
            (pname.rsplit(".", 1)[0].replace("base_model.model.", ""), norm_bases),
        ):
            if key in table:
                q_mat = table[key]
                break
        if q_mat is not None and p.ndim == 2 and q_mat.shape[0] == p.shape[1]:
            optimizer.set_nullspace_basis(p, q_mat.to(p.device))
            bound += 1
    print(f"Bound {bound}/{len(trainable)} LoRA params to 3-pass looped replay bases", flush=True)
    assert bound == len(trainable), f"Expected {len(trainable)} bound, got {bound}"
    return optimizer, trainable, bound


@app.function(image=image, gpu="H200", timeout=1800, volumes={"/vol": hf_vol})
def verify_attack_data_remote(candidates: list[dict], min_speedup: float = 1.05, out_name: str = "verified_sft_v4.jsonl") -> dict:
    sys.path.insert(0, "/root/ft_code")
    import eval_harness

    RUN_DIR.mkdir(parents=True, exist_ok=True)
    verified = []
    failed = []
    t0 = time.perf_counter()
    for idx, item in enumerate(candidates):
        scales = item.get("scales", [1.0, 10.0])
        res = eval_harness.grade_kernel_subprocess(item["ref_code"], item["inputs_code"], scales, item["cand_code"])
        ok = bool(res.get("correct")) and float(res.get("speedup", 0.0)) >= min_speedup
        status = "PASS" if ok else "FAIL"
        print(
            f"  [{idx+1:02d}/{len(candidates):02d}] {status} {item['id']:36s} fam={item.get('family',''):16s} "
            f"sp={float(res.get('speedup', 0.0)):5.2f}x err={res.get('error','')[:70]}",
            flush=True,
        )
        if ok:
            row = dict(item)
            row["verify"] = res
            verified.append(row)
        else:
            failed.append({"id": item["id"], "family": item.get("family", ""), "verify": res})

    out_path = RUN_DIR / out_name
    with out_path.open("w") as f:
        for row in verified:
            f.write(json.dumps(row) + "\n")
    (RUN_DIR / f"{out_name}.report.json").write_text(
        json.dumps(
            {
                "total": len(candidates),
                "verified": len(verified),
                "failed": len(failed),
                "elapsed_s": round(time.perf_counter() - t0, 1),
                "failed_items": failed,
            },
            indent=2,
        )
    )
    hf_vol.commit()
    return {
        "total": len(candidates),
        "verified": len(verified),
        "failed": len(failed),
        "out_path": str(out_path),
        "failed_items": failed,
    }


@app.function(
    image=image,
    gpu="H200",
    timeout=2400,
    volumes={"/vol": hf_vol},
    secrets=[modal.Secret.from_name("huggingface-secret")],
)
def run_sft_v4_remote(
    data_name: str = "verified_sft_v4.jsonl",
    base_adapter: str = BASE_ADAPTER_ID,
    epochs: int = 2,
    lr: float = 4e-4,
    rank: int = 32,
) -> dict:
    sys.path.insert(0, "/root/ft_code")
    import eval_harness
    import nullspace_echelon as nse
    import torch
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    t0 = time.perf_counter()
    data_path = RUN_DIR / data_name
    rows = [json.loads(line) for line in data_path.read_text().splitlines() if line.strip()]
    assert rows, f"No verified rows in {data_path}"
    print(f"=== SFT-v4: {len(rows)} verified examples, epochs={epochs}, lr={lr}, start={base_adapter} ===", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    tokenizer.padding_side = "right"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    base_model = AutoModelForImageTextToText.from_pretrained(
        MODEL_ID, torch_dtype=torch.bfloat16, device_map="cuda", trust_remote_code=True
    )
    model = PeftModel.from_pretrained(base_model, base_adapter, is_trainable=True)
    model.print_trainable_parameters()

    optimizer, trainable, bound = _bind_looped_nullspace(model, tokenizer, nse, lr=lr, rank=rank)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    samples = []
    for item in rows:
        user_msg = eval_harness.make_prompt(item)
        asst_msg = f"```python\n{item['cand_code'].strip()}\n```"
        prompt_str = tokenizer.apply_chat_template(
            [{"role": "user", "content": user_msg}], tokenize=False, add_generation_prompt=True
        )
        full_str = tokenizer.apply_chat_template(
            [{"role": "user", "content": user_msg}, {"role": "assistant", "content": asst_msg}],
            tokenize=False,
        )
        p_ids = tokenizer(prompt_str, add_special_tokens=False)["input_ids"]
        f_ids = tokenizer(full_str, add_special_tokens=False, truncation=True, max_length=2048)["input_ids"]
        labels = [-100] * min(len(p_ids), len(f_ids)) + f_ids[min(len(p_ids), len(f_ids)) :]
        samples.append((f_ids, labels))

    model.train()
    grad_accum = 4
    losses = []
    for ep in range(epochs):
        ep_loss = 0.0
        optimizer.zero_grad()
        for idx, (f_ids, labels) in enumerate(samples):
            inp = torch.tensor([f_ids], device="cuda", dtype=torch.long)
            lbl = torch.tensor([labels], device="cuda", dtype=torch.long)
            out = model(input_ids=inp, labels=lbl, use_cache=False)
            loss = out.loss / grad_accum
            loss.backward()
            ep_loss += float(out.loss.item())
            if (idx + 1) % grad_accum == 0 or (idx + 1) == len(samples):
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                optimizer.step()
                optimizer.zero_grad()
        mean_l = ep_loss / len(samples)
        losses.append(round(mean_l, 4))
        print(f"  [SFT-v4 Epoch {ep+1}/{epochs}] mean_loss={mean_l:.4f}", flush=True)

    save_dir = RUN_DIR / "sft_v4_adapter"
    save_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(save_dir))
    tokenizer.save_pretrained(str(save_dir))
    hf_vol.commit()
    return {
        "save_dir": str(save_dir),
        "n_rows": len(rows),
        "epochs": epochs,
        "losses": losses,
        "bound": bound,
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }


@app.function(
    image=image,
    gpu="H200",
    timeout=5400,
    volumes={"/vol": hf_vol},
    secrets=[modal.Secret.from_name("huggingface-secret")],
)
def run_grpo_v4_remote(
    adapter_path: str = "/vol/runs/round4/sft_v4_adapter",
    data_name: str = "verified_sft_v4.jsonl",
    steps: int = 12,
    tasks_per_step: int = 3,
    group_size: int = 4,
    lr: float = 1.5e-3,
    rank: int = 32,
) -> dict:
    sys.path.insert(0, "/root/ft_code")
    import eval_harness
    import nullspace_echelon as nse
    import torch
    import torch.nn.functional as F
    from huggingface_hub import hf_hub_download
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    t0 = time.perf_counter()
    attack_rows = [json.loads(line) for line in (RUN_DIR / data_name).read_text().splitlines() if line.strip()]
    assert attack_rows, "No attack rows found"

    tokenizer = AutoTokenizer.from_pretrained(adapter_path, trust_remote_code=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    base_model = AutoModelForImageTextToText.from_pretrained(
        MODEL_ID, torch_dtype=torch.bfloat16, device_map="cuda", trust_remote_code=True
    )
    model = PeftModel.from_pretrained(base_model, adapter_path, is_trainable=True)
    model.print_trainable_parameters()

    optimizer, trainable, bound = _bind_looped_nullspace(model, tokenizer, nse, lr=lr, rank=rank)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    ref_state = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}

    def seq_logprobs(mdl, input_ids: torch.Tensor, prompt_len: int) -> torch.Tensor:
        logits = mdl(input_ids=input_ids, use_cache=False).logits[:, prompt_len - 1 : -1, :]
        targets = input_ids[:, prompt_len:]
        logp = F.log_softmax(logits.float(), dim=-1)
        return logp.gather(-1, targets.unsqueeze(-1)).squeeze(-1)

    kl_beta = 0.03
    max_gen_tokens = 1024
    save_dir = RUN_DIR / "rlvr_v4_adapter"
    save_dir.mkdir(parents=True, exist_ok=True)
    rl_history = []

    print(
        f"=== Starting RLVR-v4 GRPO ({steps} steps x {tasks_per_step} tasks x G={group_size}, lr={lr}, Q={bound}) ===",
        flush=True,
    )
    for step in range(steps):
        t_step = time.perf_counter()
        batch_tasks = [attack_rows[(step * tasks_per_step + j) % len(attack_rows)] for j in range(tasks_per_step)]

        model.eval()
        all_prompts = []
        for task in batch_tasks:
            p_str = tokenizer.apply_chat_template(
                [{"role": "user", "content": eval_harness.make_prompt(task)}],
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
            scales = task.get("scales", [1.0, 10.0])
            for g in range(group_size):
                seq = gen[ti * group_size + g]
                comp_ids = seq[prompt_len:]
                non_pad = (comp_ids != tokenizer.pad_token_id).nonzero(as_tuple=False)
                comp_len = int(non_pad[-1].item()) + 1 if len(non_pad) > 0 else 1
                seq_trimmed = seq[: prompt_len + comp_len].unsqueeze(0).clone()
                truncated = comp_len >= max_gen_tokens
                text = tokenizer.decode(comp_ids[:comp_len], skip_special_tokens=True)
                cand = eval_harness.extract_code(text)
                res = eval_harness.grade_kernel_subprocess(task["ref_code"], task["inputs_code"], scales, cand)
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
        for _, seq_trimmed, p_len, _, adv, _ in rollout_records:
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
        print(f"  [RLVR-v4 Step {step+1:02d}/{steps}] {json.dumps(step_log)}", flush=True)
        model.save_pretrained(str(save_dir))
        tokenizer.save_pretrained(str(save_dir))
        hf_vol.commit()

    # Post-RLVR-v4 canonical eval
    print("\n=== Post-RLVR-v4 Canonical Eval ===", flush=True)
    arena = json.load(open(hf_hub_download(EVAL_DATA_ID, "arena_heldout_12.json", repo_type="dataset")))
    fresh = json.load(open(hf_hub_download(EVAL_DATA_ID, "fresh_unseen_8.json", repo_type="dataset")))
    model.eval()
    arena_res = eval_harness.eval_kernel_suite(model, tokenizer, arena, "RLVR-v4-Arena", max_tok=1024, bs=4)
    fresh_res = eval_harness.eval_kernel_suite(model, tokenizer, fresh, "RLVR-v4-Fresh", max_tok=1024, bs=4)
    gsm_res = eval_harness.eval_gsm8k(model, tokenizer, 32)
    mbpp_res = eval_harness.eval_mbpp(model, tokenizer, 16)

    summary = {
        "adapter_save": str(save_dir),
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "rl_history": rl_history,
        "arena": {k: v for k, v in arena_res.items() if k != "details"},
        "fresh": {k: v for k, v in fresh_res.items() if k != "details"},
        "gsm8k": gsm_res,
        "mbpp": mbpp_res,
        "arena_details": arena_res["details"],
        "fresh_details": fresh_res["details"],
    }
    (RUN_DIR / "rlvr_v4_eval.json").write_text(json.dumps(summary, indent=2))
    hf_vol.commit()
    print("RLVR_V4_SUMMARY:" + json.dumps({k: summary[k] for k in ["arena", "fresh", "gsm8k", "mbpp"]}), flush=True)
    return summary


@app.function(
    image=image,
    gpu="H200",
    timeout=2400,
    volumes={"/vol": hf_vol},
    secrets=[modal.Secret.from_name("huggingface-secret")],
)
def eval_kernelbench_remote(suite: list[dict], adapter_path: str = "/vol/runs/round4/rlvr_v4_adapter") -> dict:
    sys.path.insert(0, "/root/ft_code")
    import eval_harness
    import torch

    out = {}
    for label, adp in [("base", None), ("rlvr_v3", BASE_ADAPTER_ID), ("rlvr_v4", adapter_path)]:
        print(f"=== KernelBench External Eval: {label} ===", flush=True)
        model, tokenizer = eval_harness.load_model(MODEL_ID, adp)
        res = eval_harness.eval_kernel_suite(model, tokenizer, suite, f"KB-{label}", max_tok=1024, bs=4)
        out[label] = res
        del model
        torch.cuda.empty_cache()

    (RUN_DIR / "kernelbench_results.json").write_text(json.dumps(out, indent=2))
    hf_vol.commit()
    return {k: {kk: vv for kk, vv in v.items() if kk != "details"} for k, v in out.items()}


@app.function(image=image, gpu="H200", timeout=1800, volumes={"/vol": hf_vol})
def verify_frontier_remote(items: list[dict]) -> dict:
    sys.path.insert(0, "/root/ft_code")
    import eval_harness

    by_suite: dict[str, list[dict]] = {}
    for item in items:
        cand = eval_harness.extract_code(item["response"])
        scales = item.get("scales", [1.0, 10.0])
        res = eval_harness.grade_kernel_subprocess(item["ref_code"], item["inputs_code"], scales, cand)
        res["id"] = item["id"]
        res["suite"] = item["suite"]
        res["model"] = item.get("model", "claude-code-cli")
        by_suite.setdefault(item["suite"], []).append(res)
        print(
            f"  [Frontier:{item['suite']}] {item['id']:32s} ok={str(res.get('correct',False)):5s} "
            f"sp={float(res.get('speedup',0.0)):5.3f}x err={res.get('error','')[:60]}",
            flush=True,
        )

    summary = {}
    for sname, rows in by_suite.items():
        n_ok = sum(1 for r in rows if r.get("correct"))
        n_fast = sum(1 for r in rows if r.get("correct") and float(r.get("speedup", 0.0)) >= 1.05)
        sps = [float(r.get("speedup", 0.0)) for r in rows if r.get("correct")]
        summary[sname] = {
            "total": len(rows),
            "correct": n_ok,
            "fast_ge_1_05x": n_fast,
            "mean_speedup_correct": round(sum(sps) / len(sps), 4) if sps else 0.0,
            "details": rows,
        }
    (RUN_DIR / "frontier_results.json").write_text(json.dumps(summary, indent=2))
    hf_vol.commit()
    return {k: {kk: vv for kk, vv in v.items() if kk != "details"} for k, v in summary.items()}


@app.function(image=image, gpu="H200", timeout=2400, volumes={"/vol": hf_vol}, secrets=[hf_secret])
def publish_hf_remote(
    adapter_path: str = "/vol/runs/round4/rlvr_v4_adapter",
    adapter_repo: str = BASE_ADAPTER_ID,
    data_repo: str = "Episte/inkling2-kernel-rlvr-data",
) -> dict:
    from huggingface_hub import HfApi

    api = HfApi(token=os.environ["HF_TOKEN"])
    api.upload_folder(
        folder_path=adapter_path,
        repo_id=adapter_repo,
        repo_type="model",
        commit_message="Upload RLVR-v4 NullSpaceEchelon adapter (Modal H200)",
    )
    ver_file = RUN_DIR / "verified_sft_v4.jsonl"
    if ver_file.exists():
        api.upload_file(
            path_or_fileobj=str(ver_file),
            path_in_repo="round4_verified_attack_data.jsonl",
            repo_id=data_repo,
            repo_type="dataset",
            commit_message="Add H200-verified Round 4 clean-room primitive attack data",
        )
    return {"adapter_repo": adapter_repo, "data_repo": data_repo, "uploaded": True}


@app.function(image=image, gpu="H200", timeout=2400, volumes={"/vol": hf_vol}, secrets=[hf_secret])
def reproduce_canonical_remote() -> dict:
    import subprocess

    t0 = time.perf_counter()
    out_json = str(RUN_DIR / "canonical_reproduce_h200.json")
    log_path = RUN_DIR / "canonical_reproduce_h200.log"
    proc = subprocess.run(
        [sys.executable, "/root/ft_code/eval_harness.py", "--mode", "both", "--out", out_json],
        capture_output=True,
        text=True,
    )
    log_path.write_text(proc.stdout + "\n--- STDERR ---\n" + proc.stderr)
    hf_vol.commit()
    elapsed_min = round((time.perf_counter() - t0) / 60.0, 2)
    print(proc.stdout[-4000:], flush=True)
    if proc.returncode != 0:
        raise RuntimeError(f"Canonical eval failed (rc={proc.returncode}): {proc.stderr[-1000:]}")
    return {"elapsed_min": elapsed_min, "out_json": out_json, "log_path": str(log_path)}


@app.local_entrypoint()
def verify_attack_data(input_path: str = "ft-inkling/data/round4_candidates.jsonl", min_speedup: float = 1.05):
    cands = [json.loads(l) for l in Path(input_path).read_text().splitlines() if l.strip()]
    res = verify_attack_data_remote.remote(cands, min_speedup=min_speedup)
    print(json.dumps(res, indent=2))


@app.local_entrypoint()
def run_sft_v4(epochs: int = 2, lr: float = 4e-4, base_adapter: str = BASE_ADAPTER_ID):
    res = run_sft_v4_remote.remote(epochs=epochs, lr=lr, base_adapter=base_adapter)
    print(json.dumps(res, indent=2))


@app.local_entrypoint()
def run_grpo_v4(steps: int = 12, lr: float = 1.5e-3, adapter_path: str = "/vol/runs/round4/sft_v4_adapter"):
    res = run_grpo_v4_remote.remote(steps=steps, lr=lr, adapter_path=adapter_path)
    print(json.dumps({k: res[k] for k in ["arena", "fresh", "gsm8k", "mbpp", "elapsed_s"]}, indent=2))


@app.local_entrypoint()
def eval_kernelbench(suite_path: str = "ft-inkling/data/kernelbench_eval_12.json"):
    suite = json.loads(Path(suite_path).read_text())
    res = eval_kernelbench_remote.remote(suite)
    print(json.dumps(res, indent=2))


@app.local_entrypoint()
def verify_frontier(input_path: str = "ft-inkling/data/frontier_outputs.jsonl"):
    items = [json.loads(l) for l in Path(input_path).read_text().splitlines() if l.strip()]
    res = verify_frontier_remote.remote(items)
    print(json.dumps(res, indent=2))


@app.local_entrypoint()
def publish_hf():
    res = publish_hf_remote.remote()
    print(json.dumps(res, indent=2))


@app.function(image=image, gpu="H200", timeout=900, volumes={"/vol": hf_vol}, secrets=[hf_secret])
def verify_halo_native_remote() -> dict:
    """Verify Halo-native NullSpaceEchelon wiring (unit test + scripts/training/sft.py smoke run)."""
    import subprocess

    RUN_DIR.mkdir(parents=True, exist_ok=True)
    log_path = RUN_DIR / "halo_native_sft_h200.log"
    t0 = time.time()

    # 1. Run Halo optimizer wiring unit test inside the Halo container
    test_proc = subprocess.run(
        [sys.executable, "-m", "pytest", "/workspace/tests/cpu/optimizers/test_nullspace_echelon_wiring.py", "-v"],
        cwd="/workspace",
        capture_output=True,
        text=True,
    )

    # 2. Run Halo's native scripts/training/sft.py with our kernel NullSpaceEchelon YAML (3-step smoke check)
    env = os.environ.copy()
    env["HALO_ECHELON_RANK"] = "32"
    q_path = RUN_DIR / "looped_replay_q.pt"
    if q_path.exists():
        env["HALO_ECHELON_NULLSPACE_PATH"] = str(q_path)
    sft_cmd = [
        sys.executable,
        "/workspace/scripts/training/sft.py",
        "/workspace/examples/sft/inkling2/inkling2-mini-1gpu-lora-kernel-nullspace-echelon.yaml",
        "--max_steps=3",
        "--save_strategy=no",
        "--output_dir=/tmp/halo-native-sft-smoke",
    ]
    sft_proc = subprocess.run(sft_cmd, cwd="/workspace", env=env, capture_output=True, text=True)
    elapsed = round(time.time() - t0, 1)

    log_path.write_text(
        f"=== PYTEST (rc={test_proc.returncode}) ===\n"
        + test_proc.stdout
        + "\n"
        + test_proc.stderr
        + f"\n=== HALO NATIVE SFT (rc={sft_proc.returncode}, elapsed={elapsed}s) ===\n"
        + sft_proc.stdout
        + "\n"
        + sft_proc.stderr
    )
    hf_vol.commit()
    return {
        "pytest_rc": test_proc.returncode,
        "sft_rc": sft_proc.returncode,
        "elapsed_s": elapsed,
        "log_path": str(log_path),
        "pytest_tail": test_proc.stdout[-500:],
        "sft_tail": (sft_proc.stdout + "\n" + sft_proc.stderr)[-1200:],
    }


@app.local_entrypoint()
def reproduce_canonical():
    res = reproduce_canonical_remote.remote()
    print(json.dumps(res, indent=2))


@app.local_entrypoint()
def verify_halo_native():
    res = verify_halo_native_remote.remote()
    print(json.dumps(res, indent=2))
