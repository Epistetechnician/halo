"""Benchmark 120B+ frontier models on Baseten Serverless Model APIs vs. 4B NullSpaceEchelon RLVR-v3.

Calls https://inference.baseten.co/v1/chat/completions via the authenticated `baseten` CLI
on all 12 external KernelBench L1/L2 operators, capturing per-operator latency, token usage,
and generated Triton kernels in JSONL (for H200 verification via modal_pipeline.py::verify_frontier)
plus a compact telemetry summary in competition/artifacts/frontier/baseten_model_api_eval.json.
"""
# ruff: noqa: T201
from __future__ import annotations

import argparse
import hashlib
import json
import re
import statistics
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
KB_SUITE = REPO_ROOT / "ft-inkling" / "data" / "kernelbench_eval_12.json"
OUT_JSON = REPO_ROOT / "competition" / "artifacts" / "frontier" / "baseten_model_api_eval.json"
OUT_JSONL = REPO_ROOT / "ft-inkling" / "data" / "baseten_frontier_outputs.jsonl"


def make_prompt(item: dict) -> str:
    return (
        "Write a faster GPU implementation of the reference PyTorch function below for NVIDIA GPU (CUDA/Triton or fused PyTorch).\n"
        f"Your function MUST have the exact signature `{item['signature']}` and match the reference numerically across both normal and large-magnitude inputs.\n"
        "Return ONLY a single ```python ... ``` code block containing all necessary imports and `kernel_fn`.\n\n"
        f"Reference:\n```python\n{item['ref_code'].strip()}\n```"
    )


def extract_code(text: str) -> str:
    blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", text, flags=re.DOTALL)
    if blocks:
        for blk in reversed(blocks):
            if "def kernel_fn" in blk:
                return blk.strip()
        return blocks[-1].strip()
    return text.strip()


def run_one(model_name: str, item: dict) -> dict:
    body = {
        "model": model_name,
        "messages": [{"role": "user", "content": make_prompt(item)}],
        "temperature": 0.0,
        "max_tokens": 1536,
    }
    t0 = time.perf_counter()
    proc = subprocess.run(
        ["baseten", "model-api", "predict", "--data", json.dumps(body)],
        capture_output=True,
        text=True,
        timeout=120,
    )
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    if proc.returncode != 0:
        return {
            "model": model_name,
            "id": item["id"],
            "suite": "kernelbench_l1l2",
            "elapsed_ms": elapsed_ms,
            "error": (proc.stderr or proc.stdout)[:240],
            "code": "",
        }
    resp = json.loads(proc.stdout)
    choice = (resp.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    content = msg.get("content") or ""
    usage = resp.get("usage") or {}
    comp_tok = int(usage.get("completion_tokens", 0))
    tps = round(comp_tok / max(elapsed_ms / 1000.0, 1e-6), 1) if comp_tok else 0.0
    code = extract_code(content)
    return {
        "model": model_name,
        "id": item["id"],
        "suite": "kernelbench_l1l2",
        "elapsed_ms": elapsed_ms,
        "prompt_tokens": int(usage.get("prompt_tokens", 0)),
        "completion_tokens": comp_tok,
        "tok_per_sec": tps,
        "has_triton": "triton" in code.lower(),
        "has_kernel_fn": "def kernel_fn" in code,
        "code_sha256": hashlib.sha256(code.encode()).hexdigest(),
        "code": code,
        "ref_code": item["ref_code"],
        "inputs_code": item["inputs_code"],
        "private_scales": item.get("private_scales", [1.0, 10.0]),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--models",
        nargs="+",
        default=["openai/gpt-oss-120b", "deepseek-ai/DeepSeek-V4.1-Flash"],
    )
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    suite = json.loads(KB_SUITE.read_text())
    all_rows = []
    summary = {"platform": "Baseten Serverless Model APIs", "endpoint": "https://inference.baseten.co/v1/chat/completions", "models": {}}

    for model_name in args.models:
        print(f"=== Baseten Model API: {model_name} ({len(suite)} KernelBench L1/L2 ops) ===", flush=True)
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            rows = list(ex.map(lambda it, m=model_name: run_one(m, it), suite))
        all_rows.extend(rows)
        ok_rows = [r for r in rows if not r.get("error")]
        lat = [r["elapsed_ms"] for r in ok_rows]
        tps = [r["tok_per_sec"] for r in ok_rows if r.get("tok_per_sec")]
        summary["models"][model_name] = {
            "total_ops": len(rows),
            "succeeded_requests": len(ok_rows),
            "has_kernel_fn": sum(1 for r in ok_rows if r["has_kernel_fn"]),
            "has_triton": sum(1 for r in ok_rows if r["has_triton"]),
            "total_prompt_tokens": sum(r.get("prompt_tokens", 0) for r in ok_rows),
            "total_completion_tokens": sum(r.get("completion_tokens", 0) for r in ok_rows),
            "median_latency_ms": round(statistics.median(lat), 1) if lat else 0.0,
            "median_tok_per_sec": round(statistics.median(tps), 1) if tps else 0.0,
            "ops": [
                {k: r[k] for k in ("id", "elapsed_ms", "prompt_tokens", "completion_tokens", "tok_per_sec", "has_triton", "has_kernel_fn", "code_sha256") if k in r}
                for r in rows
            ],
        }
        for r in rows:
            print(
                f"  [{model_name}] {r['id']:32s} {r['elapsed_ms']:7.1f}ms tok={r.get('completion_tokens', 0):4d} "
                f"({r.get('tok_per_sec', 0):5.1f} tok/s) triton={r.get('has_triton')} err={r.get('error', '')[:40]}",
                flush=True,
            )

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(summary, indent=2) + "\n")
    with OUT_JSONL.open("w") as f:
        for r in all_rows:
            f.write(json.dumps(r) + "\n")
    print(f"\nSaved telemetry -> {OUT_JSON}\nSaved candidate kernels -> {OUT_JSONL}", flush=True)


if __name__ == "__main__":
    main()
