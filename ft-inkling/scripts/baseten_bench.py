"""Live Baseten Truss serving benchmark for 4B Inkling-2-Mini + NullSpaceEchelon RLVR-v3.

Runs all 12 external KernelBench L1/L2 operators + a side-by-side `base` vs `nullspace`
hot-swap comparison + a live zero-forgetting retention probe against the deployed
Baseten Truss endpoint, saving reproducible telemetry to:
    competition/artifacts/frontier/baseten_serving_eval.json

Usage:
    python ft-inkling/scripts/baseten_bench.py --model-id <BASETEN_MODEL_ID>
"""
# ruff: noqa: T201
from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
KB_SUITE = REPO_ROOT / "ft-inkling" / "data" / "kernelbench_eval_12.json"
OUT_PATH = REPO_ROOT / "competition" / "artifacts" / "frontier" / "baseten_serving_eval.json"


def call_baseten_predict(model_id: str, payload: dict, timeout_s: int = 180) -> tuple[dict, float]:
    t0 = time.perf_counter()
    proc = subprocess.run(
        ["baseten", "model", "predict", model_id, "--json", json.dumps(payload)],
        capture_output=True,
        text=True,
        timeout=timeout_s,
    )
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    if proc.returncode != 0:
        raise RuntimeError(f"baseten predict failed ({proc.returncode}): {(proc.stderr or proc.stdout)[:400]}")
    return json.loads(proc.stdout), elapsed_ms


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-id", required=True, help="Baseten model ID from `baseten model list`")
    ap.add_argument("--out", default=str(OUT_PATH))
    args = ap.parse_args()

    health, health_ms = call_baseten_predict(args.model_id, {"task": "health"})
    print(f"[baseten] health ({health_ms} ms): {health}", flush=True)

    suite = json.loads(KB_SUITE.read_text())
    rows = []
    for item in suite:
        req = {
            "task": "kernel",
            "id": item["id"],
            "mode": "nullspace",
            "ref_code": item["ref_code"],
            "signature": item["signature"],
            "inputs_code": item["inputs_code"],
            "scales": item.get("private_scales", [1.0, 10.0]),
            "max_new_tokens": 1024,
            "verify": True,
        }
        res, wall_ms = call_baseten_predict(args.model_id, req)
        ver = res.get("verification") or {}
        row = {
            "id": item["id"],
            "tokens": res.get("tokens", 0),
            "gen_ms": res.get("gen_ms", 0.0),
            "tok_per_sec": res.get("tok_per_sec", 0.0),
            "verify_ms": res.get("verify_ms", 0.0),
            "e2e_wall_ms": wall_ms,
            "compiled": bool(ver.get("compiled", False)),
            "correct": bool(ver.get("correct", False)),
            "max_err": ver.get("max_err"),
            "ref_ms": ver.get("ref_ms"),
            "cand_ms": ver.get("cand_ms"),
            "speedup": ver.get("speedup", 0.0),
            "error": ver.get("error"),
        }
        rows.append(row)
        print(
            f"  [KB12] {row['id']:32s} ok={str(row['correct']):5s} sp={float(row['speedup'] or 0):.2f}x "
            f"gen={row['gen_ms']:.0f}ms ({row['tok_per_sec']:.1f} tok/s) wall={wall_ms:.0f}ms",
            flush=True,
        )

    # Live multi-LoRA hot-swap compare on first KernelBench item
    compare_item = suite[0]
    compare_res, compare_ms = call_baseten_predict(
        args.model_id,
        {
            "task": "kernel",
            "id": compare_item["id"],
            "mode": "compare",
            "ref_code": compare_item["ref_code"],
            "signature": compare_item["signature"],
            "inputs_code": compare_item["inputs_code"],
            "scales": compare_item.get("private_scales", [1.0, 10.0]),
            "max_new_tokens": 1024,
            "verify": True,
        },
    )

    # Live retention probe
    retention_res, retention_ms = call_baseten_predict(
        args.model_id,
        {
            "task": "retention",
            "mode": "compare",
            "prompt": "A store sells notebooks for $4 each and pens for $1.50 each. If Maya buys 7 notebooks and 6 pens, how much does she spend in total? Solve step by step and end with `#### <answer>`.",
            "max_new_tokens": 256,
        },
    )

    n_ok = sum(1 for r in rows if r["correct"])
    n_fast = sum(1 for r in rows if r["correct"] and float(r["speedup"] or 0.0) >= 1.05)
    sps = [float(r["speedup"]) for r in rows if r["correct"] and r["speedup"]]
    tps = [float(r["tok_per_sec"]) for r in rows if r["tok_per_sec"]]
    gen_ms_list = [float(r["gen_ms"]) for r in rows if r["gen_ms"]]

    summary = {
        "platform": "Baseten Truss",
        "model_id": args.model_id,
        "health": health,
        "kernelbench_l1l2_12": {
            "total": len(rows),
            "correct": n_ok,
            "fast_ge_1_05x": n_fast,
            "mean_speedup_correct": round(sum(sps) / len(sps), 4) if sps else 0.0,
            "median_tok_per_sec": round(statistics.median(tps), 1) if tps else 0.0,
            "median_gen_ms": round(statistics.median(gen_ms_list), 1) if gen_ms_list else 0.0,
            "details": rows,
        },
        "hotswap_compare_demo": {
            "wall_ms": compare_ms,
            "id": compare_item["id"],
            "nullspace_verification": (compare_res.get("nullspace") or {}).get("verification"),
            "base_verification": (compare_res.get("base") or {}).get("verification"),
        },
        "retention_probe_demo": {
            "wall_ms": retention_ms,
            "nullspace_tok_per_sec": (retention_res.get("nullspace") or {}).get("tok_per_sec"),
            "nullspace_answer_tail": ((retention_res.get("nullspace") or {}).get("text") or "")[-120:],
            "base_answer_tail": ((retention_res.get("base") or {}).get("text") or "")[-120:],
        },
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(
        f"\n[baseten] DONE: {n_ok}/{len(rows)} correct, {n_fast}/{len(rows)} fast (>=1.05x), "
        f"mean speedup {summary['kernelbench_l1l2_12']['mean_speedup_correct']:.2f}x, "
        f"median {summary['kernelbench_l1l2_12']['median_tok_per_sec']} tok/s -> {out_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
