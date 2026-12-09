"""Standalone eval for the ft-inkling NullSpaceEchelon kernel post-training submission.

Scores a model on held-out GPU-kernel synthesis (correctness + speedup vs PyTorch
reference), plus GSM8K/MBPP regression checks. Runs base and/or adapted model in one
command. No tokens required: base model, adapter and eval data are public on HF.

Usage (judges' reproduce command):
    python ft-inkling/eval.py --mode both

Env knobs to shrink the run: EVAL_N_ARENA, EVAL_N_FRESH, EVAL_N_GSM8K, EVAL_N_MBPP,
EVAL_KERNEL_MAX_TOK, EVAL_KERNEL_BS, EVAL_N_KERNELBENCH.
"""
# ruff: noqa: PLC0415, T201, B905, B023, SIM115, F821
from __future__ import annotations

import argparse
import contextlib
import json
import os
import re
import subprocess
import sys
import tempfile


def extract_code(text: str) -> str:
    blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", text, flags=re.DOTALL)
    if blocks:
        for blk in reversed(blocks):
            if "def kernel_fn" in blk:
                return blk.strip()
        return blocks[-1].strip()
    return text.strip()


def grade_kernel_subprocess(ref_code: str, inputs_code: str, scales: list, cand_code: str) -> dict:
    try:
        compile(cand_code, "<cand>", "exec")
    except SyntaxError as e:
        return {"compiled": False, "correct": False, "error": f"SyntaxError: {str(e)[:220]}"}
    if "kernel_fn" not in cand_code:
        return {"compiled": True, "correct": False, "error": "AssertionError: kernel_fn not defined"}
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
        "compiled": True, "correct": True, "max_err": round(max_err, 6),
        "ref_ms": round(ref_ms, 4), "cand_ms": round(cand_ms, 4), "speedup": round(speedup, 4),
    }}))
except Exception as e:
    print("RESULT_JSON:" + json.dumps({{
        "compiled": False if isinstance(e, SyntaxError) else True, "correct": False,
        "error": f"{{type(e).__name__}}: {{str(e)[:220]}}",
    }}))
"""
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
        f.write(harness)
        path = f.name
    try:
        proc = subprocess.run([sys.executable, path], capture_output=True, text=True, timeout=60)
        for line in reversed(proc.stdout.splitlines()):
            if line.startswith("RESULT_JSON:"):
                return json.loads(line[len("RESULT_JSON:"):])
        return {"compiled": False, "correct": False, "error": (proc.stderr or proc.stdout)[-220:]}
    except subprocess.TimeoutExpired:
        return {"compiled": True, "correct": False, "error": "TimeoutExpired"}
    finally:
        with contextlib.suppress(OSError):
            os.unlink(path)


def make_prompt(item: dict) -> str:
    return (
        "Write a faster GPU implementation of the reference PyTorch function below for NVIDIA GPU (CUDA/Triton or fused PyTorch).\n"
        f"Your function MUST have the exact signature `{item['signature']}` and match the reference numerically across both normal and large-magnitude inputs.\n"
        "Return ONLY a single ```python ... ``` code block containing all necessary imports and `kernel_fn`.\n\n"
        f"Reference:\n```python\n{item['ref_code'].strip()}\n```"
    )


def generate_kernel_gens(model, tokenizer, items, max_tok, bs=32):
    """Generate kernel responses for a flat list of items, preserving item order."""
    import torch
    model.eval()
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    prompts = [tokenizer.apply_chat_template(
        [{"role": "user", "content": make_prompt(item)}], tokenize=False, add_generation_prompt=True)
        for item in items]
    gens = []
    idx = 0
    cur_bs = max(1, min(bs, len(items))) if items else 1
    while idx < len(items):
        chunk = prompts[idx:idx + cur_bs]
        try:
            enc = tokenizer(chunk, return_tensors="pt", padding=True).to("cuda")
            with torch.no_grad():
                out = model.generate(**enc, max_new_tokens=max_tok, do_sample=False, use_cache=True,
                                     pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id)
            p_len = enc["input_ids"].shape[1]
            for seq in out:
                gen_ids = seq[p_len:]
                gens.append({"n_tok": int(gen_ids.shape[0]), "text": tokenizer.decode(gen_ids, skip_special_tokens=True)})
            idx += len(chunk)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if cur_bs > 1:
                cur_bs = max(1, cur_bs // 2)
                continue
            for _ in chunk:
                gens.append({"n_tok": 0, "text": "", "gen_error": "OutOfMemoryError"})
            idx += len(chunk)
        except Exception as e:
            for _ in chunk:
                gens.append({"n_tok": 0, "text": "", "gen_error": f"{type(e).__name__}: {str(e)[:150]}"})
            idx += len(chunk)
        torch.cuda.empty_cache()
    return gens


def eval_kernel_suite(model, tokenizer, suite, tag, max_tok, bs=32, gens=None):
    from concurrent.futures import ThreadPoolExecutor

    if gens is None:
        gens = generate_kernel_gens(model, tokenizer, suite, max_tok, bs=bs)
    if len(gens) != len(suite):
        raise ValueError(f"generated {len(gens)} responses for {len(suite)} suite items")

    def grade(item, gen):
        res = {"id": item["id"], "n_tok": gen["n_tok"], "truncated": gen["n_tok"] >= max_tok}
        if "gen_error" in gen:
            res.update({"compiled": False, "correct": False, "error": f"eval-crash: {gen['gen_error']}"})
            return res
        cand = extract_code(gen["text"])
        scales = item.get("private_scales", [1.0, 10.0])
        try:
            res.update(grade_kernel_subprocess(item["ref_code"], item["inputs_code"], scales, cand))
        except Exception as e:
            res.update({"compiled": False, "correct": False, "error": f"grade-crash: {type(e).__name__}: {str(e)[:150]}"})
        return res

    with ThreadPoolExecutor(max_workers=4) as ex:
        results = list(ex.map(lambda it_g: grade(*it_g), zip(suite, gens)))
    for res in results:
        print(f"  [{tag}] {res['id']:32s} tok={res['n_tok']:4d} ok={str(res.get('correct', False)):5s} "
              f"sp={float(res.get('speedup', 0.0)):5.3f}x err={res.get('error', '')[:60]}", flush=True)
    if not results:
        return {"total": 0, "correct": 0, "correct_rate": 0.0, "fast_ge_1_05x": 0, "fast_rate": 0.0,
                "mean_speedup_correct": 0.0, "truncated": 0, "details": []}
    n_ok = sum(1 for r in results if r.get("correct"))
    n_fast = sum(1 for r in results if r.get("correct") and float(r.get("speedup", 0.0)) >= 1.05)
    sps = [float(r.get("speedup", 0.0)) for r in results if r.get("correct")]
    return {
        "total": len(results), "correct": n_ok, "correct_rate": round(n_ok / len(results), 4),
        "fast_ge_1_05x": n_fast, "fast_rate": round(n_fast / len(results), 4),
        "mean_speedup_correct": round(sum(sps) / len(sps), 4) if sps else 0.0,
        "truncated": sum(1 for r in results if r["truncated"]), "details": results,
    }


def eval_gsm8k(model, tokenizer, n, gsm=None):
    import torch
    if gsm is None:
        from datasets import load_dataset
        gsm = load_dataset("openai/gsm8k", "main", split="test").select(range(n))
    ok = 0
    bs = 16
    for i in range(0, n, bs):
        batch = [gsm[j] for j in range(i, min(i + bs, n))]
        prompts = [tokenizer.apply_chat_template(
            [{"role": "user", "content": f"{r['question']}\nSolve step by step and end with `#### <answer>`."}],
            tokenize=False, add_generation_prompt=True) for r in batch]
        enc = tokenizer(prompts, return_tensors="pt", padding=True).to("cuda")
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=384, do_sample=False, use_cache=True,
                                 pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id)
        p_len = enc["input_ids"].shape[1]
        for row, seq in zip(batch, out):
            txt = tokenizer.decode(seq[p_len:], skip_special_tokens=True)
            gold = row["answer"].split("####")[-1].strip().replace(",", "")
            mm = re.findall(r"####\s*(-?[\d,\.]+)", txt)
            pred = mm[-1].replace(",", "").strip() if mm else ""
            if not pred:
                nums = re.findall(r"-?\d+(?:\.\d+)?", txt)
                pred = nums[-1] if nums else ""
            if pred == gold:
                ok += 1
    return {"correct": ok, "total": n, "accuracy": round(ok / n, 4) if n else 0.0}


def _run_mbpp_test(code_and_tests):
    code, test_list = code_and_tests
    test_code = code + "\n" + "\n".join(test_list) + "\n"
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
        tf.write(test_code)
        tpath = tf.name
    try:
        p = subprocess.run([sys.executable, tpath], capture_output=True, text=True, timeout=10)
        return p.returncode == 0
    except Exception as exc:
        print(f"[eval_mbpp] sample error: {type(exc).__name__}", file=sys.stderr)
        return False
    finally:
        with contextlib.suppress(OSError):
            os.unlink(tpath)


def eval_mbpp(model, tokenizer, n, mbpp=None):
    from concurrent.futures import ThreadPoolExecutor

    import torch
    if mbpp is None:
        from datasets import load_dataset
        mbpp = load_dataset("google-research-datasets/mbpp", "sanitized", split="test").select(range(n))
    ok = 0
    bs = 16
    pending = []
    for i in range(0, n, bs):
        batch = [mbpp[j] for j in range(i, min(i + bs, n))]
        prompts = [tokenizer.apply_chat_template(
            [{"role": "user", "content": (
                f"Write a Python function to solve the task below so it passes the assertions.\n"
                f"Task: {r['prompt']}\nExample test: {r['test_list'][0]}\n"
                "Return ONLY a single ```python ... ``` code block."
            )}],
            tokenize=False, add_generation_prompt=True) for r in batch]
        enc = tokenizer(prompts, return_tensors="pt", padding=True).to("cuda")
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=384, do_sample=False, use_cache=True,
                                 pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id)
        p_len = enc["input_ids"].shape[1]
        for row, seq in zip(batch, out):
            txt = tokenizer.decode(seq[p_len:], skip_special_tokens=True)
            blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", txt, flags=re.DOTALL)
            code = blocks[-1] if blocks else txt
            pending.append((code, row["test_list"]))
    if pending:
        with ThreadPoolExecutor(max_workers=8) as ex:
            ok = sum(1 for passed in ex.map(_run_mbpp_test, pending) if passed)
    return {"correct": ok, "total": n, "pass_at_1": round(ok / n, 4) if n else 0.0}


def load_model(model_id, adapter_id=None, base_model=None, tokenizer=None):
    import torch
    from transformers import AutoModelForImageTextToText, AutoTokenizer
    if tokenizer is None:
        tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
        tokenizer.padding_side = "left"
    model = base_model
    if model is None:
        model = AutoModelForImageTextToText.from_pretrained(
            model_id, trust_remote_code=True, dtype=torch.bfloat16, device_map="cuda")
    if adapter_id:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter_id)
        model = model.merge_and_unload()
    return model, tokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["base", "final", "both"], default="both")
    ap.add_argument("--model", default="thinkingmachines/Inkling-2-Mini")
    ap.add_argument("--adapter", default="Episte/inkling2-mini-kernel-nullspace")
    ap.add_argument("--eval-data", default="Episte/inkling2-kernel-eval")
    ap.add_argument("--out", default="/tmp/ft_inkling_eval_results.json")
    ap.add_argument("--report_to", default="none")
    args = ap.parse_args()

    n_arena = int(os.environ.get("EVAL_N_ARENA", "12"))
    n_fresh = int(os.environ.get("EVAL_N_FRESH", "8"))
    n_gsm = int(os.environ.get("EVAL_N_GSM8K", "32"))
    n_mbpp = int(os.environ.get("EVAL_N_MBPP", "16"))
    n_kb = int(os.environ.get("EVAL_N_KERNELBENCH", "12"))
    max_tok = int(os.environ.get("EVAL_KERNEL_MAX_TOK", "1024"))
    kernel_bs = int(os.environ.get("EVAL_KERNEL_BS", "32"))

    from datasets import load_dataset
    from huggingface_hub import hf_hub_download
    arena = json.load(open(hf_hub_download(args.eval_data, "arena_heldout_12.json", repo_type="dataset")))[:n_arena]
    fresh = json.load(open(hf_hub_download(args.eval_data, "fresh_unseen_8.json", repo_type="dataset")))[:n_fresh]
    kb_path = os.path.join(os.path.dirname(__file__), "data", "kernelbench_eval_12.json")
    kernelbench = json.load(open(kb_path))[:n_kb]
    gsm_ds = load_dataset("openai/gsm8k", "main", split="test").select(range(n_gsm)) if n_gsm > 0 else None
    mbpp_ds = load_dataset("google-research-datasets/mbpp", "sanitized", split="test").select(range(n_mbpp)) if n_mbpp > 0 else None

    modes = ["base", "final"] if args.mode == "both" else [args.mode]
    results = {}
    cached_base = None
    cached_tok = None
    for mode in modes:
        print(f"=== Evaluating {mode} ===", flush=True)
        adapter = args.adapter if mode == "final" else None
        model, tokenizer = load_model(args.model, adapter, base_model=cached_base, tokenizer=cached_tok)
        cached_tok = tokenizer
        kernel_suites = [("arena", arena), ("fresh", fresh), ("kernelbench", kernelbench)]
        flat_kernel_items = [item for _, suite in kernel_suites for item in suite]
        print(f"=== Generating {len(flat_kernel_items)} kernel responses for {mode} ===", flush=True)
        kernel_gens = generate_kernel_gens(model, tokenizer, flat_kernel_items, max_tok, bs=kernel_bs)
        print(f"=== Generated {len(kernel_gens)} kernel responses for {mode} ===", flush=True)
        offsets = {}
        pos = 0
        for key, suite in kernel_suites:
            offsets[key] = (pos, pos + len(suite))
            pos += len(suite)

        r = {}
        for key, fn in [
            ("arena", lambda: eval_kernel_suite(
                model, tokenizer, arena, f"{mode}-arena", max_tok, bs=kernel_bs,
                gens=kernel_gens[slice(*offsets["arena"])])),
            ("fresh", lambda: eval_kernel_suite(
                model, tokenizer, fresh, f"{mode}-fresh", max_tok, bs=kernel_bs,
                gens=kernel_gens[slice(*offsets["fresh"])])),
            ("kernelbench", lambda: eval_kernel_suite(
                model, tokenizer, kernelbench, f"{mode}-kernelbench", max_tok, bs=kernel_bs,
                gens=kernel_gens[slice(*offsets["kernelbench"])])),
            ("gsm8k", lambda: eval_gsm8k(model, tokenizer, n_gsm, gsm=gsm_ds)),
            ("mbpp", lambda: eval_mbpp(model, tokenizer, n_mbpp, mbpp=mbpp_ds)),
        ]:
            try:
                r[key] = fn()
            except Exception as e:
                r[key] = {"error": f"{type(e).__name__}: {str(e)[:200]}"}
                import torch as _t
                _t.cuda.empty_cache()
        try:
            with open(f"/tmp/results_{mode}_partial.json", "w") as _pf:
                json.dump(r, _pf, default=str)
            if os.path.isdir("/outputs"):
                with open(f"/outputs/results_{mode}_partial.json", "w") as _pf:
                    json.dump(r, _pf, default=str)
        except Exception as exc:
            print(f"[eval] partial save skipped: {type(exc).__name__}: {exc}", file=sys.stderr)
        results[mode] = {k: {kk: vv for kk, vv in v.items() if kk != "details"} for k, v in r.items()}
        results[mode]["arena_details"] = r["arena"]["details"]
        results[mode]["fresh_details"] = r["fresh"]["details"]
        results[mode]["kernelbench_details"] = r["kernelbench"]["details"]
        if args.mode == "both" and mode == "base":
            cached_base = model
        else:
            del model
            cached_base = None
            import torch
            torch.cuda.empty_cache()
        print(f"RESULTS_{mode.upper()}_JSON:" + json.dumps(results[mode]), flush=True)

    with open(args.out, "w") as f:
        json.dump(results, f, indent=1)
    print(f"Wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
