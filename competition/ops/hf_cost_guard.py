#!/usr/bin/env python3
# ruff: noqa
"""Cost-safe Hugging Face Jobs control plane for Halo/Inkling experiments.

Shared state lives in ~/.local/share/halo-gpu-ops so concurrent local agent
sessions can coordinate through one ledger instead of ad-hoc shell loops.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from huggingface_hub import HfApi
from huggingface_hub.utils import get_token

STATE_DIR = Path(os.environ.get("HALO_GPU_OPS_DIR", Path.home() / ".local/share/halo-gpu-ops"))
STATE_DIR.mkdir(parents=True, exist_ok=True)
EVENTS = STATE_DIR / "events.jsonl"
ACTIVE = STATE_DIR / "active_jobs.json"
LAUNCHES = STATE_DIR / "launches.jsonl"
POLICY = STATE_DIR / "policy.json"

RATES = {
    "h200": 5.00,
    "rtx-pro-6000": 2.75,
    "a100-large": 2.50,
    "a10g-large": 1.50,
    "t4-medium": 0.60,
}
RUNNING = {"RUNNING", "PENDING", "SCHEDULED"}
TERMINAL = {"COMPLETED", "ERROR", "STOPPED", "CANCELED"}
PROTECTED_ACTIVE = {
    # Central scale2 comparison and jobs already underway before this controller.
    "6b132f9adccc34da944f4ef3",
    "6b132fb35f905d9800573714",
    "6b132fb3dccc34da944f4fb9",
    "6b133535dccc34da944f6ce8",
    "6b133cd15f905d9800577021",
}
DEFAULT_BUNDLE_REVISION = "67a1324fda5df2ff5061473e85b4d81951c3bee6"


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


def stage(job) -> str:
    value = getattr(getattr(job, "status", None), "stage", None)
    return str(value or "UNKNOWN").upper()


def label(job) -> str:
    return (getattr(job, "labels", None) or {}).get("name", "")


def cost(job) -> float:
    durations = getattr(job, "durations", None)
    secs = getattr(durations, "total_secs", None) or getattr(durations, "running_secs", None) or 0
    return round((secs / 3600.0) * RATES.get(getattr(job, "flavor", ""), 0.0), 4)


def jobrow(job) -> dict:
    return {
        "id": getattr(job, "id", None),
        "label": label(job),
        "stage": stage(job),
        "flavor": getattr(job, "flavor", None),
        "created_at": str(getattr(job, "created_at", "")),
        "running_secs": getattr(getattr(job, "durations", None), "running_secs", None),
        "estimated_cost_usd": cost(job),
        "url": getattr(job, "url", None),
    }


def append_jsonl(path: Path, row: dict) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, sort_keys=True) + "\n")


def inspect_active(api: HfApi) -> list[dict]:
    rows = []
    for item in api.list_jobs():
        if stage(item) not in RUNNING:
            continue
        try:
            rows.append(jobrow(api.inspect_job(job_id=item.id)))
        except Exception as exc:
            rows.append({"id": item.id, "stage": stage(item), "inspect_error": str(exc)})
    return rows


def audit(api: HfApi) -> int:
    rows = inspect_active(api)
    payload = {"updated_at": utcnow(), "active": rows, "estimated_active_cost_usd": round(sum(r.get("estimated_cost_usd", 0) for r in rows), 4)}
    ACTIVE.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    append_jsonl(EVENTS, {"ts": utcnow(), "event": "audit", **payload})
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


def duplicate_groups(rows: list[dict]) -> dict[str, list[dict]]:
    groups: dict[str, list[dict]] = {}
    for row in rows:
        if row.get("label"):
            groups.setdefault(row["label"], []).append(row)
    return {k: sorted(v, key=lambda r: r.get("created_at", "")) for k, v in groups.items() if len(v) > 1}


def monitor(api: HfApi, interval: int, enforce: bool, once: bool) -> int:
    print(f"monitor state={STATE_DIR} interval={interval}s enforce={enforce}", flush=True)
    seen_terminal: set[str] = set()
    while True:
        rows = inspect_active(api)
        payload = {"updated_at": utcnow(), "active": rows, "estimated_active_cost_usd": round(sum(r.get("estimated_cost_usd", 0) for r in rows), 4)}
        ACTIVE.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        append_jsonl(EVENTS, {"ts": utcnow(), "event": "poll", **payload})
        for row in rows:
            print(f"{row.get('label') or row.get('id')} {row.get('stage')} {row.get('flavor')} ${row.get('estimated_cost_usd', 0):.2f}", flush=True)
        # Cancellation policy is intentionally narrow: only exact duplicate labels,
        # never the protected pre-existing comparison jobs, and only in enforce mode.
        if enforce:
            for name, dupes in duplicate_groups(rows).items():
                keep = dupes[0]
                for row in dupes[1:]:
                    jid = row.get("id")
                    if not jid or jid in PROTECTED_ACTIVE:
                        continue
                    try:
                        api.cancel_job(job_id=jid)
                        append_jsonl(EVENTS, {"ts": utcnow(), "event": "cancel_duplicate", "label": name, "canceled": jid, "kept": keep.get("id")})
                        print(f"canceled duplicate {jid} for {name}; kept {keep.get('id')}", flush=True)
                    except Exception as exc:
                        append_jsonl(EVENTS, {"ts": utcnow(), "event": "cancel_duplicate_failed", "label": name, "job": jid, "error": str(exc)})
        if once:
            return 0
        time.sleep(interval)


def active_label_exists(api: HfApi, name: str) -> str | None:
    for row in inspect_active(api):
        if row.get("label") == name:
            return row.get("id")
    return None


def launch_arm(api: HfApi, args: argparse.Namespace) -> int:
    name = args.name or f"{args.tag}-{args.arm}" + ("" if args.arm == "adamw" else f"s{args.slack_rank}")
    existing = active_label_exists(api, name)
    if existing and not args.allow_duplicate:
        raise SystemExit(f"refusing duplicate active job label {name}: {existing}")
    if args.stage != "final" and args.flavor == "h200" and not args.allow_h200:
        raise SystemExit("policy refusal: exploratory H200 launch; use rtx-pro-6000/a100-large or pass --allow-h200 with --stage final")
    rate = RATES[args.flavor]
    max_hours = args.max_cost_usd / rate
    timeout_secs = min(args.timeout_secs, int(max_hours * 3600))
    if timeout_secs < 600:
        raise SystemExit(f"policy refusal: budget allows only {timeout_secs}s on {args.flavor}")
    revision = args.revision or api.dataset_info(args.bundle_repo).sha
    command = [
        "bash", "-c",
        "pip install -q huggingface_hub 2>&1 | tail -1; "
        f"python3 -c \"from huggingface_hub import snapshot_download; snapshot_download('{args.bundle_repo}', repo_type='dataset', revision='{revision}', local_dir='/tmp/code')\" "
        "&& chmod +x /tmp/code/run_arm.sh && bash /tmp/code/run_arm.sh",
    ]
    env = {
        "ARM": args.arm,
        "SEED": str(args.seed),
        "SLACK_RANK": str(args.slack_rank),
        "TAG": args.tag,
        "TRAIN_ROWS": str(args.train_rows),
        "EVAL_ROWS": str(args.eval_rows),
        "EXEC_EVAL_LIMIT": str(args.exec_eval_limit),
        "EVAL_BATCH_SIZE": str(args.eval_batch_size),
        "HF_HUB_ENABLE_HF_TRANSFER": "1",
    }
    job = api.run_job(
        image="python:3.12",
        command=command,
        env=env,
        secrets={"HF_TOKEN": get_token()} if get_token() else None,
        flavor=args.flavor,
        timeout=timeout_secs,
        labels={"name": name, "stage": args.stage, "cost_guard": "1"},
    )
    row = {
        "ts": utcnow(), "event": "launch", "id": job.id, "label": name, "stage": args.stage,
        "flavor": args.flavor, "timeout_secs": timeout_secs, "max_cost_usd": args.max_cost_usd,
        "bundle_revision": revision, "env": env, "url": getattr(job, "url", None),
    }
    append_jsonl(LAUNCHES, row)
    append_jsonl(EVENTS, row)
    print(json.dumps(row, indent=2, sort_keys=True))
    return 0


def write_policy() -> None:
    POLICY.write_text(json.dumps({
        "updated_at": utcnow(),
        "default_exploratory_flavor": "rtx-pro-6000",
        "h200_requires": "stage=final or explicit --allow-h200; economically justified only when end-to-end speedup >=1.82x or memory requires it",
        "experiment_gate": {"explore": "128-256 train rows, 32-64 eval rows", "promote": "512 train rows only for promising arms", "final": "1024 train rows / 256 eval rows with AdamW control"},
        "duplicate_policy": "refuse duplicate active labels; enforce mode cancels only duplicate non-protected jobs",
        "protected_active_jobs": sorted(PROTECTED_ACTIVE),
        "bundle_revision": DEFAULT_BUNDLE_REVISION,
    }, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("audit")
    mon = sub.add_parser("monitor")
    mon.add_argument("--interval", type=int, default=120)
    mon.add_argument("--enforce", action="store_true")
    mon.add_argument("--once", action="store_true")
    launch = sub.add_parser("launch-arm")
    launch.add_argument("--arm", choices=["adamw", "nullspace"], required=True)
    launch.add_argument("--slack-rank", type=int, default=6)
    launch.add_argument("--seed", type=int, default=17)
    launch.add_argument("--tag", default="pilot")
    launch.add_argument("--name")
    launch.add_argument("--stage", choices=["explore", "promote", "final"], default="explore")
    launch.add_argument("--flavor", default="rtx-pro-6000", choices=sorted(RATES))
    launch.add_argument("--max-cost-usd", type=float, default=3.00)
    launch.add_argument("--timeout-secs", type=int, default=3600)
    launch.add_argument("--train-rows", type=int, default=256)
    launch.add_argument("--eval-rows", type=int, default=64)
    launch.add_argument("--exec-eval-limit", type=int, default=64)
    launch.add_argument("--eval-batch-size", type=int, default=8)
    launch.add_argument("--bundle-repo", default="Episte/inkling-proof-code")
    launch.add_argument("--revision", default=DEFAULT_BUNDLE_REVISION)
    launch.add_argument("--allow-h200", action="store_true")
    launch.add_argument("--allow-duplicate", action="store_true")
    args = parser.parse_args()
    write_policy()
    api = HfApi()
    if args.cmd == "audit":
        return audit(api)
    if args.cmd == "monitor":
        return monitor(api, args.interval, args.enforce, args.once)
    if args.cmd == "launch-arm":
        return launch_arm(api, args)
    return 2


if __name__ == "__main__":
    sys.exit(main())
