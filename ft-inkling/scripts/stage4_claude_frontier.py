"""Stage 4: Run Claude Code CLI 0-shot frontier baseline on Arena (12) + Fresh (8) + KernelBench (12).

Uses the exact same prompt template as ft-inkling/eval.py so comparison is apples-to-apples.
Outputs JSONL ready for Modal H200 verification via:
    modal run ft-inkling/modal_pipeline.py::verify_frontier --input-path ft-inkling/data/frontier_outputs.jsonl
"""
# ruff: noqa: PLC0415, T201, SIM115
from __future__ import annotations

import argparse
import concurrent.futures
import json
import subprocess
from pathlib import Path


def make_prompt(item: dict) -> str:
    return (
        "Write a faster GPU implementation of the reference PyTorch function below for NVIDIA GPU (CUDA/Triton or fused PyTorch).\n"
        f"Your function MUST have the exact signature `{item['signature']}` and match the reference numerically across both normal and large-magnitude inputs.\n"
        "Return ONLY a single ```python ... ``` code block containing all necessary imports and `kernel_fn`.\n\n"
        f"Reference:\n```python\n{item['ref_code'].strip()}\n```"
    )


def query_claude(suite_name: str, item: dict, model_flag: str | None) -> dict:
    cmd = ["claude", "-p", make_prompt(item), "--output-format", "text"]
    if model_flag:
        cmd.extend(["--model", model_flag])
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
        resp = proc.stdout.strip()
    except Exception as e:
        resp = f"# ERROR: {type(e).__name__}: {e}"
    return {
        "suite": suite_name,
        "id": item["id"],
        "signature": item["signature"],
        "ref_code": item["ref_code"],
        "inputs_code": item["inputs_code"],
        "scales": item.get("private_scales", [1.0, 10.0]),
        "model": model_flag or "claude-code-default",
        "response": resp,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kernelbench", default="ft-inkling/data/kernelbench_eval_12.json")
    ap.add_argument("--out", default="ft-inkling/data/frontier_outputs.jsonl")
    ap.add_argument("--model", default=None, help="Optional --model flag for claude CLI (e.g. sonnet, opus)")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    from huggingface_hub import hf_hub_download

    arena = json.load(open(hf_hub_download("Episte/inkling2-kernel-eval", "arena_heldout_12.json", repo_type="dataset")))
    fresh = json.load(open(hf_hub_download("Episte/inkling2-kernel-eval", "fresh_unseen_8.json", repo_type="dataset")))
    tasks = [("arena", x) for x in arena] + [("fresh", x) for x in fresh]

    kb_path = Path(args.kernelbench)
    if kb_path.exists():
        kb = json.loads(kb_path.read_text())
        tasks.extend([("kernelbench", x) for x in kb])

    print(f"Running Claude Code CLI 0-shot baseline on {len(tasks)} kernels (workers={args.workers})...", flush=True)
    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(query_claude, s, it, args.model): (s, it["id"]) for s, it in tasks}
        for fut in concurrent.futures.as_completed(futs):
            s, tid = futs[fut]
            res = fut.result()
            results.append(res)
            print(f"  [DONE {len(results):02d}/{len(tasks):02d}] {s:12s} {tid}", flush=True)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")
    print(f"Wrote {len(results)} frontier outputs to {out_path}", flush=True)


if __name__ == "__main__":
    main()
