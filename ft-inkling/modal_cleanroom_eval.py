"""Clean-room H200 reproduction check for the committed ft-inkling eval.

Builds a fresh clone from a bare repository snapshot of the committed `work` branch,
runs exactly `python ft-inkling/eval.py --mode both --report_to none` inside it, and
returns the result JSON plus coarse timing phases. The bare-repository tarball is rebuilt from committed `work` locally before the
Modal image is materialized, so uncommitted working-tree edits are never tested
accidentally.
"""

from __future__ import annotations

# ruff: noqa: T201
import json
import os
import subprocess
import sys
import tarfile
import time
from pathlib import Path

import modal

APP_NAME = "ft-inkling-cleanroom-eval"
BARE_TARBALL = "/tmp/halo-cleanroom-bare.tar.gz"
LOCAL_OUTPUT = "/tmp/ft_inkling_cleanroom_eval_result.json"

def _build_bare_snapshot() -> str:
    """Create a bare single-branch snapshot of committed local `work` for the image."""
    repo_root = Path(__file__).resolve().parents[1]
    head = subprocess.run(
        ["git", "rev-parse", "work"], cwd=repo_root, capture_output=True, text=True, check=True
    ).stdout.strip()
    bare = Path("/tmp/halo-cleanroom-bare.git")
    tarball = Path(BARE_TARBALL)
    subprocess.run(["rm", "-rf", str(bare), str(tarball)], check=True)
    subprocess.run(
        ["git", "clone", "--bare", "--single-branch", "--branch", "work", str(repo_root), str(bare)],
        check=True,
        capture_output=True,
        text=True,
    )
    bare_head = subprocess.run(
        ["git", "--git-dir", str(bare), "rev-parse", "work^{commit}"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    if bare_head != head:
        raise RuntimeError(f"bare snapshot head mismatch: {bare_head} != {head}")
    subprocess.run(["tar", "-czf", str(tarball), "-C", "/tmp", bare.name], check=True)
    print(f"Built clean-room snapshot of work@{head} at {tarball}", flush=True)
    return head


def _snapshot_head_if_local() -> str | None:
    """Build the snapshot before image materialization when imported locally.

    Modal also imports this module inside the container, where the checkout and its
    `.git` metadata do not exist; image construction there must not shell out to git.
    """
    repo_root = Path(__file__).resolve().parents[1]
    if not (repo_root / ".git").exists():
        return None
    return _build_bare_snapshot()


EXPECTED_HEAD = _snapshot_head_if_local()

app = modal.App(APP_NAME)

image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0", add_python=None)
    .add_local_file(BARE_TARBALL, "/tmp/halo-cleanroom-bare.tar.gz", copy=True)
    .env(
        {
            "TOKENIZERS_PARALLELISM": "false",
            "PYTHONUNBUFFERED": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        }
    )
)


def _run(cmd: list[str], cwd: str | None = None, timeout: int = 300) -> str:
    proc = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=timeout)
    if proc.returncode != 0:
        raise RuntimeError(f"{cmd} failed: {proc.stderr[-1000:]}")
    return proc.stdout.strip()


def _download_probe() -> dict:
    probe_code = r'''
import json, time
from huggingface_hub import hf_hub_download, snapshot_download
out = {}
t = time.time(); snapshot_download("thinkingmachines/Inkling-2-Mini"); out["base_model_download_sec"] = round(time.time() - t, 2)
t = time.time(); snapshot_download("Episte/inkling2-mini-kernel-nullspace"); out["adapter_download_sec"] = round(time.time() - t, 2)
t = time.time()
hf_hub_download("Episte/inkling2-kernel-eval", "arena_heldout_12.json", repo_type="dataset")
hf_hub_download("Episte/inkling2-kernel-eval", "fresh_unseen_8.json", repo_type="dataset")
out["kernel_eval_data_download_sec"] = round(time.time() - t, 2)
t = time.time()
from datasets import load_dataset
load_dataset("openai/gsm8k", "main", split="test")
load_dataset("google-research-datasets/mbpp", "sanitized", split="test")
out["regression_data_download_sec"] = round(time.time() - t, 2)
print("PROBE_JSON:" + json.dumps(out))
'''
    env = os.environ.copy()
    env["HF_HOME"] = "/tmp/hf-download-probe"
    env["HF_HUB_CACHE"] = "/tmp/hf-download-probe/hub"
    subprocess.run(["rm", "-rf", "/tmp/hf-download-probe"], check=True)
    started = time.time()
    proc = subprocess.run(
        [sys.executable, "-c", probe_code],
        capture_output=True,
        text=True,
        timeout=1200,
        env=env,
    )
    elapsed = round(time.time() - started, 2)
    if proc.returncode != 0:
        return {"error": proc.stderr[-1000:], "elapsed_sec": elapsed}
    marker = "PROBE_JSON:"
    for line in reversed(proc.stdout.splitlines()):
        if line.startswith(marker):
            out = json.loads(line[len(marker):])
            out["elapsed_sec"] = elapsed
            return out
    return {"error": "probe produced no JSON", "elapsed_sec": elapsed, "stderr": proc.stderr[-1000:]}


@app.function(image=image, gpu="H200", timeout=3600, ephemeral_disk=524288)
def cleanroom_eval(expected_head: str) -> dict:
    wall0 = time.time()
    phase: dict[str, float] = {"start": wall0}

    with tarfile.open("/tmp/halo-cleanroom-bare.tar.gz", "r:gz") as tf:
        tf.extractall("/tmp")
    phase["bare_extracted"] = time.time()

    subprocess.run(["rm", "-rf", "/tmp/cleanroom"], check=True)
    subprocess.run(["git", "config", "--global", "--add", "safe.directory", "/tmp/halo-cleanroom-bare.git"], check=True)
    _run(["git", "clone", "/tmp/halo-cleanroom-bare.git", "/tmp/cleanroom"], timeout=300)
    _run(["git", "checkout", "work"], cwd="/tmp/cleanroom", timeout=120)
    head = _run(["git", "rev-parse", "HEAD"], cwd="/tmp/cleanroom")
    status = _run(["git", "status", "--porcelain"], cwd="/tmp/cleanroom")
    if head != expected_head:
        raise RuntimeError(f"fresh checkout HEAD mismatch: {head} != {expected_head}")
    if status:
        raise RuntimeError(f"fresh checkout is not clean: {status}")
    phase["fresh_checkout_ready"] = time.time()

    env = os.environ.copy()
    for key in list(env):
        if key.startswith("EVAL_"):
            del env[key]
    env["HF_HOME"] = "/tmp/hf-eval-cold"
    env["HF_HUB_CACHE"] = "/tmp/hf-eval-cold/hub"
    subprocess.run(["rm", "-rf", "/tmp/hf-eval-cold"], check=True)

    cmd = ["python", "ft-inkling/eval.py", "--mode", "both", "--report_to", "none"]
    command_start = time.time()
    events: dict[str, float] = {"command_start": command_start}
    log_lines: list[str] = []
    proc = subprocess.Popen(
        cmd,
        cwd="/tmp/cleanroom",
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        env=env,
    )
    assert proc.stdout is not None
    for raw_line in proc.stdout:
        now = time.time()
        line = raw_line.rstrip("\r\n")
        stamp = round(now - command_start, 1)
        log_lines.append(f"[{stamp:7.1f}s] {line}")
        print(log_lines[-1], flush=True)
        if "=== Evaluating base ===" in line:
            events.setdefault("base_header", now)
        if "=== Evaluating final ===" in line:
            events.setdefault("final_header", now)
        if line.startswith("=== Generating ") and " for base ===" in line:
            events.setdefault("base_kernel_generation_start", now)
        if line.startswith("=== Generated ") and " for base ===" in line:
            events.setdefault("base_kernel_generation_end", now)
        if line.startswith("=== Generating ") and " for final ===" in line:
            events.setdefault("final_kernel_generation_start", now)
        if line.startswith("=== Generated ") and " for final ===" in line:
            events.setdefault("final_kernel_generation_end", now)
        if line.startswith("Wrote /tmp/ft_inkling_eval_results.json"):
            events.setdefault("results_written", now)
    rc = proc.wait()
    command_end = time.time()
    events["command_end"] = command_end
    if rc != 0:
        return {
            "ok": False,
            "returncode": rc,
            "head": head,
            "events_rel_sec": {k: round(v - command_start, 2) for k, v in events.items()},
            "log_tail": log_lines[-160:],
        }

    result_path = Path("/tmp/ft_inkling_eval_results.json")
    result_json = json.loads(result_path.read_text()) if result_path.exists() else None
    phase["eval_finished"] = command_end

    probe = _download_probe()
    end = time.time()
    events_rel = {k: round(v - command_start, 2) for k, v in events.items()}
    base_span = round(events.get("final_header", command_end) - events.get("base_header", command_start), 2)
    final_span = round(command_end - events.get("final_header", command_start), 2)
    pre_base_span = round(events.get("base_header", command_start) - command_start, 2)

    return {
        "ok": result_json is not None,
        "head": head,
        "expected_head": expected_head,
        "checkout_clean": not status,
        "command": "python ft-inkling/eval.py --mode both --report_to none",
        "wall_clock": {
            "repo_setup_sec": round(phase["fresh_checkout_ready"] - wall0, 2),
            "command_total_sec": round(command_end - command_start, 2),
            "pre_base_data_span_sec": pre_base_span,
            "base_model_download_plus_base_eval_span_sec": base_span,
            "adapter_and_final_model_load_plus_final_eval_span_sec": final_span,
            "cold_download_probe": probe,
            "download_probe_note": "Probe uses a second cold HF cache after the exact command; subtract base_model_download_sec from the base span for an approximate base-eval-only time.",
        },
        "events_rel_sec": events_rel,
        "results": result_json,
        "log_tail": log_lines[-120:],
        "total_job_sec": round(end - wall0, 2),
    }


@app.local_entrypoint()
def main() -> None:
    started = time.time()
    if EXPECTED_HEAD is None:
        raise RuntimeError("clean-room snapshot was not built locally")
    print("Launching one Modal H200 clean-room reproduction job...", flush=True)
    out = cleanroom_eval.remote(EXPECTED_HEAD)
    out["local_wall_including_queue_sec"] = round(time.time() - started, 2)
    Path(LOCAL_OUTPUT).write_text(json.dumps(out, indent=1))
    print(f"Wrote {LOCAL_OUTPUT}")
    print(json.dumps({"ok": out.get("ok"), "wall_clock": out.get("wall_clock"), "head": out.get("head")}, indent=2))
    if not out.get("ok"):
        raise SystemExit(1)
