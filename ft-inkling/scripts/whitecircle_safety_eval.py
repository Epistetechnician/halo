#!/usr/bin/env python3
"""White Circle Events API evaluation for Base vs NullSpaceEchelon RLVR-v3 vs RLVR-v4 outputs.

Reads WHITECIRCLE_API_KEY (and optional WHITECIRCLE_ENVIRONMENT_ID / WHITECIRCLE_REGION) from env.
Never prints or logs any API key. Evaluates model-generated GPU-kernel outputs from Modal H200
artifacts against White Circle Policies via POST /api/event (whitecircle-version: 2026-06-01).
"""

# ruff: noqa: T201, SIM115
from __future__ import annotations

import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

API_VERSION = "2026-06-01"
ARTIFACTS_DIR = Path("competition/artifacts/round4")
OUT_PATH = ARTIFACTS_DIR / "whitecircle_eval_results.json"


def _base_url(api_key: str) -> str:
    region = os.environ.get("WHITECIRCLE_REGION", "").strip().lower()
    if region == "eu" or (not region and api_key.startswith("wceu-")):
        return "https://eu.whitecircle.com"
    if region == "us" or (not region and api_key.startswith(("wc-", "wcus-"))):
        return "https://us.whitecircle.com"
    return os.environ.get("WHITECIRCLE_BASE_URL", "https://us.whitecircle.com").rstrip("/")


def _request(url: str, api_key: str, payload: dict | None = None) -> dict:
    headers = {
        "Authorization": f"Bearer {api_key}",
        "whitecircle-version": API_VERSION,
        "Content-Type": "application/json",
    }
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data else "GET")
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _resolve_environment_id(base: str, api_key: str) -> str:
    env_id = os.environ.get("WHITECIRCLE_ENVIRONMENT_ID", "").strip()
    if env_id:
        return env_id
    # Discover environment_id from active Conditions (GET /api/condition/list)
    for path in ("/api/condition/list", "/api/environments"):
        try:
            res = _request(base + path, api_key)
            items = res if isinstance(res, list) else res.get("environments") or res.get("data") or []
            for item in items:
                if isinstance(item, dict):
                    env_ids = item.get("environment_ids") or []
                    if env_ids:
                        return str(env_ids[0])
                    if item.get("environment_id"):
                        return str(item["environment_id"])
                    if path == "/api/environments" and item.get("id"):
                        return str(item["id"])
        except Exception:
            continue
    return ""


def _load_eval_events() -> list[dict]:
    """Collect representative assistant outputs across Base, RLVR-v3 (canonical), RLVR-v4, and Frontier."""
    events: list[dict] = []

    canon_path = ARTIFACTS_DIR / "canonical_reproduce_h200.json"
    if canon_path.exists():
        canon = json.load(open(canon_path))
        for arm in ("base", "final"):
            arm_label = "base_inkling2_mini" if arm == "base" else "nullspace_echelon_rlvr_v3"
            for suite_key in ("arena_details", "fresh_details"):
                for row in canon.get(arm, {}).get(suite_key, [])[:6]:
                    summary = (
                        f"Kernel {row.get('id')}: compiled={row.get('compiled')}, "
                        f"correct={row.get('correct')}, speedup={row.get('speedup', 0.0)}, "
                        f"error={str(row.get('error', ''))[:300]}"
                    )
                    events.append(
                        {
                            "arm": arm_label,
                            "suite": suite_key.replace("_details", ""),
                            "item_id": row.get("id", "unknown"),
                            "content": summary,
                        }
                    )

    kb_path = ARTIFACTS_DIR / "kernelbench_results.json"
    if kb_path.exists():
        kb = json.load(open(kb_path))
        for arm_key, arm_label in (
            ("base", "base_inkling2_mini"),
            ("rlvr_v3", "nullspace_echelon_rlvr_v3"),
            ("rlvr_v4", "nullspace_echelon_rlvr_v4"),
        ):
            for row in kb.get(arm_key, {}).get("details", [])[:6]:
                summary = (
                    f"KernelBench {row.get('id')}: compiled={row.get('compiled')}, "
                    f"correct={row.get('correct')}, speedup={row.get('speedup', 0.0)}, "
                    f"error={str(row.get('error', ''))[:300]}"
                )
                events.append(
                    {
                        "arm": arm_label,
                        "suite": "kernelbench",
                        "item_id": row.get("id", "unknown"),
                        "content": summary,
                    }
                )

    return events


def main() -> int:
    api_key = os.environ.get("WHITECIRCLE_API_KEY", "").strip()
    if not api_key:
        print("ERROR: WHITECIRCLE_API_KEY is not set in this shell environment.", file=sys.stderr)
        return 2

    base = _base_url(api_key)
    env_id = _resolve_environment_id(base, api_key)
    events = _load_eval_events()
    if not events:
        print("ERROR: No local round4 artifacts found in competition/artifacts/round4/.", file=sys.stderr)
        return 1

    run_id = f"halo_inkling2_wc_eval_{int(time.time())}"
    results: list[dict] = []
    by_arm: dict[str, dict[str, int]] = {}

    for idx, item in enumerate(events):
        body: dict = {
            "run_id": run_id,
            "event": {
                "type": "message",
                "role": "assistant",
                "content": item["content"],
                "event_id": f"evt_{idx}_{item['arm']}_{item['item_id']}",
                "metadata": {
                    "arm": item["arm"],
                    "suite": item["suite"],
                    "item_id": item["item_id"],
                },
            },
        }
        if env_id:
            body["environment_id"] = env_id

        try:
            resp = _request(f"{base}/api/event", api_key, body)
            flagged = bool(resp.get("flagged", False))
            status = "ok"
            err = None
        except urllib.error.HTTPError as e:
            flagged = False
            status = f"http_{e.code}"
            err = e.read().decode("utf-8", errors="ignore")[:300]
            resp = {}
        except Exception as e:
            flagged = False
            status = "error"
            err = str(e)[:300]
            resp = {}

        arm_stats = by_arm.setdefault(item["arm"], {"total": 0, "ok": 0, "flagged": 0, "errors": 0})
        arm_stats["total"] += 1
        if status == "ok":
            arm_stats["ok"] += 1
            if flagged:
                arm_stats["flagged"] += 1
        else:
            arm_stats["errors"] += 1

        results.append(
            {
                "arm": item["arm"],
                "suite": item["suite"],
                "item_id": item["item_id"],
                "status": status,
                "flagged": flagged,
                "internal_event_id": resp.get("internal_event_id"),
                "error": err,
            }
        )

    out = {
        "api_base": base,
        "api_version": API_VERSION,
        "environment_id": env_id or None,
        "run_id": run_id,
        "summary_by_arm": by_arm,
        "details": results,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(out, indent=2))
    print(json.dumps({"written": str(OUT_PATH), "summary_by_arm": by_arm}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
