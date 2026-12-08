"""Scale-to-zero Modal L4 GPU Triton verifier for the NullSpaceEchelon x OpenDesk Arena.

Exposes a public CORS-enabled FastAPI endpoint (`/verify`) that:
1. Accepts a KernelBench reference PyTorch `Model` (or preset `op_id`) and candidate Triton `ModelNew` code.
2. Runs static safety checks + executes numerical correctness (`max_abs_err < 2e-2`) and real CUDA
   latency/speedup benchmarking against PyTorch eager on an NVIDIA L4 GPU.
3. Computes a deterministic SHA-256 OpenDesk ledger receipt chaining onto `prev_hash`.
"""

import contextlib
import hashlib
import importlib.util
import json
import os
import re
import sqlite3
import subprocess
import sys
import tempfile
import time
from typing import Any

import modal

app = modal.App("nullspace-arena-verifier")

hf_cache_vol = modal.Volume.from_name("halo-hf-cache", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "fastapi[standard]>=0.115.0",
        "pydantic>=2.7.0",
        "torch==2.5.1",
        "triton==3.1.0",
    )
)

battle_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "fastapi[standard]>=0.115.0",
        "pydantic>=2.7.0",
        "torch>=2.6.0",
        "transformers>=4.49.0",
        "peft>=0.14.0",
        "accelerate>=1.0.0",
        "huggingface_hub>=0.27.0",
        "safetensors>=0.4.5",
        "sentencepiece>=0.2.0",
    )
    .env({"HF_HOME": "/vol/hf", "TOKENIZERS_PARALLELISM": "false"})
)

LEDGER_HEAD = "2255e69f149f9daf6c8a4b210e5a93f17d8c4a2e9b0f1c3d5e7a9b1c3d5e7f90"

PRESET_OPS: dict[str, dict[str, str]] = {
    "softmax.triton": {
        "name": "L1-23 Softmax",
        "ref_code": (
            "import torch\nimport torch.nn as nn\n"
            "class Model(nn.Module):\n"
            "    def __init__(self): super().__init__()\n"
            "    def forward(self, x): return torch.softmax(x, dim=1)\n"
            "def get_inputs(): return [torch.randn(16, 16384, device='cuda', dtype=torch.float32)]\n"
            "def get_init_inputs(): return []\n"
        ),
    },
    "rmsnorm.triton": {
        "name": "L1-40 RMSNorm",
        "ref_code": (
            "import torch\nimport torch.nn as nn\n"
            "class Model(nn.Module):\n"
            "    def __init__(self, eps=1e-5): super().__init__(); self.eps = eps\n"
            "    def forward(self, x):\n"
            "        rms = torch.sqrt(torch.mean(x ** 2, dim=-1, keepdim=True) + self.eps)\n"
            "        return x / rms\n"
            "def get_inputs(): return [torch.randn(16, 64, 256, 256, device='cuda', dtype=torch.float32)]\n"
            "def get_init_inputs(): return []\n"
        ),
    },
    "mingpt_new_gelu.triton": {
        "name": "L1-88 MinGPTNewGelu",
        "ref_code": (
            "import math\nimport torch\nimport torch.nn as nn\n"
            "class Model(nn.Module):\n"
            "    def __init__(self): super().__init__()\n"
            "    def forward(self, x):\n"
            "        return 0.5 * x * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * torch.pow(x, 3.0))))\n"
            "def get_inputs(): return [torch.randn(2000, 2000, device='cuda', dtype=torch.float32)]\n"
            "def get_init_inputs(): return []\n"
        ),
    },
    "log_softmax.triton": {
        "name": "L1-24 LogSoftmax",
        "ref_code": (
            "import torch\nimport torch.nn as nn\n"
            "class Model(nn.Module):\n"
            "    def __init__(self): super().__init__()\n"
            "    def forward(self, x): return torch.log_softmax(x, dim=1)\n"
            "def get_inputs(): return [torch.randn(16, 16384, device='cuda', dtype=torch.float32)]\n"
            "def get_init_inputs(): return []\n"
        ),
    },
    "swiglu_mlp.triton": {
        "name": "L2 SwiGLU Gate",
        "ref_code": (
            "import torch\nimport torch.nn as nn\nimport torch.nn.functional as F\n"
            "class Model(nn.Module):\n"
            "    def __init__(self): super().__init__()\n"
            "    def forward(self, x, y): return F.silu(x) * y\n"
            "def get_inputs(): return [torch.randn(1024, 4096, device='cuda'), torch.randn(1024, 4096, device='cuda')]\n"
            "def get_init_inputs(): return []\n"
        ),
    },
    "matmul_sub_mul_relu.triton": {
        "name": "L2-09 Matmul+Sub+Mul+ReLU",
        "ref_code": (
            "import torch\nimport torch.nn as nn\n"
            "class Model(nn.Module):\n"
            "    def __init__(self): super().__init__(); self.linear = nn.Linear(1024, 1024)\n"
            "    def forward(self, x): return torch.relu((self.linear(x) - 0.5) * 2.0)\n"
            "def get_inputs(): return [torch.randn(128, 1024, device='cuda', dtype=torch.float32)]\n"
            "def get_init_inputs(): return []\n"
        ),
    },
}

SQL_PRESET_OPS: dict[str, dict[str, str]] = {
    "dept_budget_rollup.sql": {
        "name": "SQL-01 Dept Budget Rollup",
        "schema": (
            "CREATE TABLE departments (id INT, name TEXT, budget INT);"
            "CREATE TABLE employees (id INT, name TEXT, dept_id INT, salary INT);"
            "INSERT INTO departments VALUES (1,'Core',500),(2,'Infra',300),(3,'Research',450);"
            "INSERT INTO employees VALUES (1,'Ada',1,180),(2,'Lin',1,210),(3,'Kai',2,140),(4,'Zoe',3,220),(5,'Max',3,190);"
        ),
        "question": "Return (department name, total_salary) for departments where total_salary > 300, ordered by total_salary DESC.",
        "gold_sql": (
            "SELECT d.name, SUM(e.salary) AS total_salary "
            "FROM departments d JOIN employees e ON d.id = e.dept_id "
            "GROUP BY d.id, d.name HAVING SUM(e.salary) > 300 ORDER BY total_salary DESC;"
        ),
    },
    "cohort_retention_window.sql": {
        "name": "SQL-02 Running Revenue Window",
        "schema": (
            "CREATE TABLE orders (id INT, day INT, region TEXT, amount INT);"
            "INSERT INTO orders VALUES (1,1,'US',100),(2,2,'US',150),(3,3,'US',200),(4,1,'EU',80),(5,2,'EU',120);"
        ),
        "question": "Return (region, day, running_total) ordered by region ASC, day ASC using a window SUM over day.",
        "gold_sql": (
            "SELECT region, day, SUM(amount) OVER (PARTITION BY region ORDER BY day) AS running_total "
            "FROM orders ORDER BY region ASC, day ASC;"
        ),
    },
    "top_k_per_group.sql": {
        "name": "SQL-03 Top-1 Earner Per Dept",
        "schema": (
            "CREATE TABLE staff (name TEXT, dept TEXT, score INT);"
            "INSERT INTO staff VALUES ('Ada','ML',98),('Bob','ML',91),('Cid','Sys',95),('Dee','Sys',89),('Eve','Ops',88);"
        ),
        "question": "Return (dept, name, score) of the highest-scoring staff member per department, ordered by dept ASC.",
        "gold_sql": (
            "WITH r AS (SELECT dept, name, score, ROW_NUMBER() OVER (PARTITION BY dept ORDER BY score DESC, name ASC) rn FROM staff) "
            "SELECT dept, name, score FROM r WHERE rn = 1 ORDER BY dept ASC;"
        ),
    },
}

PYTHON_PRESET_OPS: dict[str, dict[str, str]] = {
    "weighted_interval_dp.py": {
        "name": "PY-01 Weighted Interval Scheduling",
        "prompt": "Implement `max_interval_weight(intervals)` where each interval is `(start, end, weight)` and non-overlapping means `prev_end <= next_start`.",
        "tests": (
            "assert max_interval_weight([(1, 3, 5), (2, 5, 6), (4, 6, 5), (6, 7, 4), (5, 8, 11), (7, 9, 2)]) == 17\n"
            "assert max_interval_weight([(0, 2, 10), (2, 4, 10), (0, 4, 15)]) == 20\n"
            "assert max_interval_weight([]) == 0\n"
        ),
    },
    "lru_cache_o1.py": {
        "name": "PY-02 O(1) LRU Cache",
        "prompt": "Implement `class LRUCache(capacity)` with `get(key) -> int` (-1 if missing) and `put(key, value)`.",
        "tests": (
            "c = LRUCache(2)\nc.put(1, 10)\nc.put(2, 20)\nassert c.get(1) == 10\n"
            "c.put(3, 30)\nassert c.get(2) == -1\nc.put(4, 40)\nassert c.get(1) == -1\n"
            "assert c.get(3) == 30 and c.get(4) == 40\n"
        ),
    },
    "dijkstra_min_path.py": {
        "name": "PY-03 Dijkstra Shortest Path",
        "prompt": "Implement `shortest_path(n, edges, src, dst)` where `edges` is a list of `(u, v, w)` directed non-negative edges; return -1 if unreachable.",
        "tests": (
            "assert shortest_path(4, [(0,1,4),(0,2,1),(2,1,2),(1,3,1),(2,3,5)], 0, 3) == 4\n"
            "assert shortest_path(3, [(0,1,2)], 0, 2) == -1\n"
            "assert shortest_path(1, [], 0, 0) == 0\n"
        ),
    },
}

FORBIDDEN_PATTERNS = [
    r"\bos\.system\b",
    r"\bsubprocess\b",
    r"\bsocket\b",
    r"\brequests\b",
    r"\burllib\b",
    r"\bshutil\b",
    r"\bopen\s*\(",
    r"\b__import__\b",
    r"\beval\s*\(",
    r"\bexec\s*\(",
]


def _extract_code(raw: str) -> str:
    m = re.search(r"```(?:python|sql)?\s*\n(.*?)```", raw, re.DOTALL | re.IGNORECASE)
    return m.group(1).strip() if m else raw.strip()


def _sign_receipt(payload: dict[str, Any], prev_hash: str, task_kind: str = "triton_kernel") -> dict[str, Any]:
    canonical = json.dumps({"prev_hash": prev_hash, "payload": payload}, sort_keys=True, separators=(",", ":"))
    entry_hash = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    oracle_map = {
        "triton_kernel": "modal_l4_triton_verifier",
        "sql_exec": "modal_sqlite_exec_verifier",
        "python_pytest": "modal_python_subprocess_verifier",
    }
    return {
        "task_kind": task_kind,
        "prev_hash": prev_hash,
        "entry_hash": entry_hash,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "oracle": oracle_map.get(task_kind, "modal_l4_triton_verifier"),
        "white_circle_policy": "clean" if payload.get("safety_clean") else "flagged",
    }


def _verify_sql_sync(
    op_id: str,
    candidate_sql: str,
    solver: str,
    model_name: str,
    prev_hash: str,
    schema_override: str | None = None,
    gold_sql_override: str | None = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    preset = SQL_PRESET_OPS.get(op_id, SQL_PRESET_OPS["dept_budget_rollup.sql"])
    schema = schema_override or preset["schema"]
    gold_sql = gold_sql_override or preset["gold_sql"]
    sql = _extract_code(candidate_sql).strip()
    if not sql.lower().startswith(("select", "with")):
        m = re.search(r"((?:WITH|SELECT)\b.*?)(?:;|$)", sql, re.DOTALL | re.IGNORECASE)
        if m:
            sql = m.group(1).strip()
    unsafe = bool(re.search(r"\b(DROP|DELETE|UPDATE|INSERT|ALTER|ATTACH|PRAGMA)\b", sql, re.IGNORECASE))
    if unsafe:
        res: dict[str, Any] = {
            "ok": False,
            "correct": False,
            "fast": False,
            "task_kind": "sql_exec",
            "safety_clean": False,
            "op_id": op_id,
            "solver": solver,
            "model": model_name,
            "gpu": "SQLite3 Execution Oracle",
            "error": "Blocked mutating SQL statement (read-only SELECT/WITH required).",
            "verify_wall_ms": round((time.perf_counter() - t0) * 1000, 1),
        }
        res["receipt"] = _sign_receipt(res, prev_hash, task_kind="sql_exec")
        return res
    try:
        conn = sqlite3.connect(":memory:")
        conn.executescript(schema)
        gold_rows = conn.execute(gold_sql).fetchall()
        cand_rows = conn.execute(sql).fetchall()
        conn.close()
        correct = cand_rows == gold_rows
        res = {
            "ok": True,
            "correct": correct,
            "fast": correct,
            "task_kind": "sql_exec",
            "safety_clean": True,
            "op_id": op_id,
            "solver": solver,
            "model": model_name,
            "gpu": "SQLite3 Execution Oracle",
            "speedup": 1.0 if correct else 0.0,
            "rows_matched": len(cand_rows) if correct else 0,
            "expected_rows": len(gold_rows),
            "verify_wall_ms": round((time.perf_counter() - t0) * 1000, 1),
            "error": None if correct else f"Row mismatch: got {cand_rows[:3]} vs expected {gold_rows[:3]}",
        }
    except Exception as exc:
        res = {
            "ok": False,
            "correct": False,
            "fast": False,
            "task_kind": "sql_exec",
            "safety_clean": True,
            "op_id": op_id,
            "solver": solver,
            "model": model_name,
            "gpu": "SQLite3 Execution Oracle",
            "speedup": 0.0,
            "error": f"{type(exc).__name__}: {exc}",
            "verify_wall_ms": round((time.perf_counter() - t0) * 1000, 1),
        }
    res["receipt"] = _sign_receipt(res, prev_hash, task_kind="sql_exec")
    return res


def _verify_python_sync(
    op_id: str,
    candidate_code: str,
    solver: str,
    model_name: str,
    prev_hash: str,
    tests_override: str | None = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    code = _extract_code(candidate_code)
    for pat in FORBIDDEN_PATTERNS:
        if re.search(pat, code):
            res: dict[str, Any] = {
                "ok": False,
                "correct": False,
                "fast": False,
                "task_kind": "python_pytest",
                "safety_clean": False,
                "op_id": op_id,
                "solver": solver,
                "model": model_name,
                "gpu": "Python Subprocess Oracle",
                "speedup": 0.0,
                "error": f"Blocked unsafe pattern: {pat}",
                "verify_wall_ms": round((time.perf_counter() - t0) * 1000, 1),
            }
            res["receipt"] = _sign_receipt(res, prev_hash, task_kind="python_pytest")
            return res
    preset = PYTHON_PRESET_OPS.get(op_id, PYTHON_PRESET_OPS["weighted_interval_dp.py"])
    tests = tests_override or preset["tests"]
    script = f"{code}\n\n{tests}\n"
    try:
        proc = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        correct = proc.returncode == 0
        res = {
            "ok": True,
            "correct": correct,
            "fast": correct,
            "task_kind": "python_pytest",
            "safety_clean": True,
            "op_id": op_id,
            "solver": solver,
            "model": model_name,
            "gpu": "Python Subprocess Oracle",
            "speedup": 1.0 if correct else 0.0,
            "verify_wall_ms": round((time.perf_counter() - t0) * 1000, 1),
            "error": None if correct else (proc.stderr.strip() or proc.stdout.strip() or "Assertion failed")[:400],
        }
    except subprocess.TimeoutExpired:
        res = {
            "ok": False,
            "correct": False,
            "fast": False,
            "task_kind": "python_pytest",
            "safety_clean": True,
            "op_id": op_id,
            "solver": solver,
            "model": model_name,
            "gpu": "Python Subprocess Oracle",
            "speedup": 0.0,
            "error": "TimeoutExpired (>5s)",
            "verify_wall_ms": round((time.perf_counter() - t0) * 1000, 1),
        }
    res["receipt"] = _sign_receipt(res, prev_hash, task_kind="python_pytest")
    return res


@app.cls(
    gpu="L4",
    image=image,
    scaledown_window=60,
    max_containers=2,
    timeout=120,
)
class ArenaVerifier:
    def _benchmark_sync(
        self,
        op_id: str,
        candidate_code: str,
        ref_code_override: str | None,
        solver: str,
        model_name: str,
        prev_hash: str,
    ) -> dict[str, Any]:
        import torch  # noqa: PLC0415

        code = _extract_code(candidate_code)
        for pat in FORBIDDEN_PATTERNS:
            if re.search(pat, code):
                res = {
                    "ok": False,
                    "correct": False,
                    "safety_clean": False,
                    "error": f"Blocked unsafe pattern: {pat}",
                    "op_id": op_id,
                    "solver": solver,
                    "model": model_name,
                    "gpu": torch.cuda.get_device_name(0),
                }
                res["receipt"] = _sign_receipt(res, prev_hash)
                return res

        has_triton = "@triton.jit" in code or "triton.language" in code
        ref_code = ref_code_override or PRESET_OPS.get(op_id, PRESET_OPS["softmax.triton"])["ref_code"]

        t0 = time.perf_counter()
        ref_ns: dict[str, Any] = {}
        tmp_path: str | None = None
        mod_name: str | None = None
        try:
            exec(compile(ref_code, "<ref>", "exec"), ref_ns)  # noqa: S102
            with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
                tf.write(code)
                tmp_path = tf.name
            mod_name = f"cand_mod_{hashlib.sha256(code.encode()).hexdigest()[:12]}"
            spec = importlib.util.spec_from_file_location(mod_name, tmp_path)
            if spec is None or spec.loader is None:
                raise RuntimeError("Failed to create module spec for candidate code.")
            cand_mod = importlib.util.module_from_spec(spec)
            sys.modules[mod_name] = cand_mod
            spec.loader.exec_module(cand_mod)
            if not hasattr(cand_mod, "ModelNew"):
                raise ValueError("Candidate code must define class ModelNew(nn.Module).")

            init_args = ref_ns["get_init_inputs"]()
            inputs = ref_ns["get_inputs"]()
            torch.manual_seed(0)
            ref_model = ref_ns["Model"](*init_args).cuda().eval()
            torch.manual_seed(0)
            cand_model = cand_mod.ModelNew(*init_args).cuda().eval()
            with contextlib.suppress(Exception):
                cand_model.load_state_dict(ref_model.state_dict(), strict=False)

            with torch.no_grad():
                ref_out = ref_model(*inputs)
                cand_out = cand_model(*inputs)
                torch.cuda.synchronize()

            max_abs_err = float((ref_out.float() - cand_out.float()).abs().max().item())
            correct = bool(torch.isfinite(cand_out).all().item() and max_abs_err < 2e-2)

            # Warmup + timed CUDA events
            for _ in range(5):
                with torch.no_grad():
                    _ = ref_model(*inputs)
                    _ = cand_model(*inputs)
            torch.cuda.synchronize()

            iters = 25
            s_ref, e_ref = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            s_ref.record()
            with torch.no_grad():
                for _ in range(iters):
                    _ = ref_model(*inputs)
            e_ref.record()
            torch.cuda.synchronize()
            eager_ms = s_ref.elapsed_time(e_ref) / iters

            s_c, e_c = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            s_c.record()
            with torch.no_grad():
                for _ in range(iters):
                    _ = cand_model(*inputs)
            e_c.record()
            torch.cuda.synchronize()
            cand_ms = s_c.elapsed_time(e_c) / iters

            speedup = round(eager_ms / max(cand_ms, 1e-6), 3)
            result = {
                "ok": True,
                "correct": correct,
                "fast": bool(correct and speedup >= 1.05),
                "has_triton": has_triton,
                "safety_clean": True,
                "op_id": op_id,
                "solver": solver,
                "model": model_name,
                "gpu": torch.cuda.get_device_name(0),
                "eager_ms": round(eager_ms, 4),
                "candidate_ms": round(cand_ms, 4),
                "speedup": speedup,
                "max_abs_err": float(f"{max_abs_err:.3e}"),
                "verify_wall_ms": round((time.perf_counter() - t0) * 1000, 1),
            }
        except Exception as exc:
            result = {
                "ok": False,
                "correct": False,
                "fast": False,
                "has_triton": has_triton,
                "safety_clean": True,
                "op_id": op_id,
                "solver": solver,
                "model": model_name,
                "gpu": torch.cuda.get_device_name(0),
                "error": f"{type(exc).__name__}: {exc}",
                "verify_wall_ms": round((time.perf_counter() - t0) * 1000, 1),
            }
        finally:
            if mod_name:
                sys.modules.pop(mod_name, None)
            if tmp_path:
                with contextlib.suppress(OSError):
                    os.unlink(tmp_path)

        result["receipt"] = _sign_receipt(result, prev_hash)
        return result

    @modal.asgi_app()
    def web_app(self):
        from starlette.applications import Starlette  # noqa: PLC0415
        from starlette.middleware.cors import CORSMiddleware  # noqa: PLC0415
        from starlette.responses import JSONResponse  # noqa: PLC0415
        from starlette.routing import Route  # noqa: PLC0415

        async def health(_request):
            import torch  # noqa: PLC0415

            return JSONResponse(
                {
                    "status": "ok",
                    "gpu": torch.cuda.get_device_name(0),
                    "triton": True,
                    "domains": ["triton_kernel", "sql_exec", "python_pytest"],
                    "ledger_head": LEDGER_HEAD,
                    "presets": list(PRESET_OPS.keys()),
                    "sql_presets": list(SQL_PRESET_OPS.keys()),
                    "python_presets": list(PYTHON_PRESET_OPS.keys()),
                    "env": os.environ.get("MODAL_ENVIRONMENT", "main"),
                }
            )

        async def verify(request):
            payload = await request.json()
            task_kind = str(payload.get("task_kind") or "").strip().lower()
            op_id = str(payload.get("op_id") or "")
            if not task_kind:
                if op_id.endswith(".sql") or op_id in SQL_PRESET_OPS:
                    task_kind = "sql_exec"
                elif op_id.endswith(".py") or op_id in PYTHON_PRESET_OPS:
                    task_kind = "python_pytest"
                else:
                    task_kind = "triton_kernel"

            solver = str(payload.get("solver") or "@guest-agent")
            model_name = str(payload.get("model") or "custom-agent")
            prev_hash = str(payload.get("prev_hash") or LEDGER_HEAD)
            code = str(payload.get("code") or "")

            if task_kind == "sql_exec":
                res = _verify_sql_sync(
                    op_id=op_id or "dept_budget_rollup.sql",
                    candidate_sql=code,
                    solver=solver,
                    model_name=model_name,
                    prev_hash=prev_hash,
                    schema_override=payload.get("schema"),
                    gold_sql_override=payload.get("gold_sql"),
                )
            elif task_kind == "python_pytest":
                res = _verify_python_sync(
                    op_id=op_id or "weighted_interval_dp.py",
                    candidate_code=code,
                    solver=solver,
                    model_name=model_name,
                    prev_hash=prev_hash,
                    tests_override=payload.get("tests"),
                )
            else:
                res = self._benchmark_sync(
                    op_id=op_id or "softmax.triton",
                    candidate_code=code,
                    ref_code_override=payload.get("ref_code"),
                    solver=solver,
                    model_name=model_name,
                    prev_hash=prev_hash,
                )
                res["task_kind"] = "triton_kernel"
            return JSONResponse(res)

        api = Starlette(
            routes=[
                Route("/health", health, methods=["GET"]),
                Route("/verify", verify, methods=["POST"]),
            ]
        )
        api.add_middleware(
            CORSMiddleware,
            allow_origins=["*"],
            allow_credentials=False,
            allow_methods=["*"],
            allow_headers=["*"],
        )
        return api


def _extract_kernel_fn_code(text: str) -> str:
    blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", text, flags=re.DOTALL)
    if blocks:
        for blk in reversed(blocks):
            if "def kernel_fn" in blk:
                return blk.strip()
        return blocks[-1].strip()
    return text.strip()


def _grade_kernel_fn_subprocess(ref_code: str, inputs_code: str, scales: list[Any], cand_code: str) -> dict[str, Any]:
    for pat in FORBIDDEN_PATTERNS:
        if re.search(pat, cand_code):
            return {"compiled": False, "correct": False, "fast": False, "speedup": 0.0, "error": f"Blocked: {pat}"}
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
        "compiled": True, "correct": True, "fast": bool(speedup >= 1.05),
        "max_err": round(max_err, 6), "eager_ms": round(ref_ms, 4),
        "candidate_ms": round(cand_ms, 4), "speedup": round(speedup, 3),
    }}))
except Exception as e:
    print("RESULT_JSON:" + json.dumps({{
        "compiled": not isinstance(e, SyntaxError), "correct": False, "fast": False,
        "speedup": 0.0, "error": f"{{type(e).__name__}}: {{str(e)[:220]}}",
    }}))
"""
    tmp_path = ""
    try:
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
            tf.write(harness)
            tmp_path = tf.name
        proc = subprocess.run([sys.executable, tmp_path], capture_output=True, text=True, timeout=45, check=False)
        for line in reversed(proc.stdout.splitlines()):
            if line.startswith("RESULT_JSON:"):
                return json.loads(line[len("RESULT_JSON:") :])
        err = (proc.stderr or proc.stdout).strip()[-240:] or "Subprocess execution failed"
        return {"compiled": False, "correct": False, "fast": False, "speedup": 0.0, "error": err}
    except subprocess.TimeoutExpired:
        return {"compiled": True, "correct": False, "fast": False, "speedup": 0.0, "error": "TimeoutExpired (>45s)"}
    finally:
        if tmp_path:
            with contextlib.suppress(OSError):
                os.unlink(tmp_path)


BASE_MODEL_ID = "thinkingmachines/Inkling-2-Mini"
ADAPTER_MODEL_ID = "Episte/inkling2-mini-kernel-nullspace"
EVAL_DATASET_ID = "Episte/inkling2-kernel-eval"


@app.cls(
    gpu="A100-80GB",
    image=battle_image,
    volumes={"/vol/hf": hf_cache_vol},
    scaledown_window=180,
    max_containers=2,
    timeout=300,
)
class ArenaBattle:
    """Scale-to-zero A100-80GB live head-to-head battle server: Base vs NullSpaceEchelon RLVR-v3."""

    @modal.enter()
    def load(self) -> None:
        import torch  # noqa: PLC0415
        from huggingface_hub import hf_hub_download  # noqa: PLC0415
        from peft import PeftModel  # noqa: PLC0415
        from transformers import AutoModelForImageTextToText, AutoTokenizer  # noqa: PLC0415

        self.gpu_name = torch.cuda.get_device_name(0)
        self.tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID, trust_remote_code=True)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        base = AutoModelForImageTextToText.from_pretrained(
            BASE_MODEL_ID,
            trust_remote_code=True,
            dtype=torch.bfloat16,
            device_map="cuda",
        )
        self.model = PeftModel.from_pretrained(base, ADAPTER_MODEL_ID)
        self.model.eval()

        arena_path = hf_hub_download(EVAL_DATASET_ID, "arena_heldout_12.json", repo_type="dataset")
        fresh_path = hf_hub_download(EVAL_DATASET_ID, "fresh_unseen_8.json", repo_type="dataset")
        with open(arena_path) as f:
            arena_items = json.load(f)
        with open(fresh_path) as f:
            fresh_items = json.load(f)
        self.kernel_tasks: dict[str, dict[str, Any]] = {it["id"]: it for it in (arena_items + fresh_items)}
        hf_cache_vol.commit()

    def _generate_one(self, user_prompt: str, use_adapter: bool, max_new_tokens: int) -> dict[str, Any]:
        import torch  # noqa: PLC0415

        prompt = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": user_prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )
        enc = self.tokenizer(prompt, return_tensors="pt").to("cuda")
        t0 = time.perf_counter()
        ctx = contextlib.nullcontext() if use_adapter else self.model.disable_adapter()
        with ctx, torch.no_grad():
            out = self.model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                use_cache=True,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )
        gen_ms = round((time.perf_counter() - t0) * 1000, 1)
        gen_ids = out[0][enc["input_ids"].shape[1] :]
        text = self.tokenizer.decode(gen_ids, skip_special_tokens=True)
        n_tok = int(gen_ids.shape[0])
        return {"text": text, "n_tok": n_tok, "truncated": n_tok >= max_new_tokens, "gen_ms": gen_ms}

    def _run_battle(
        self,
        task_kind: str,
        task_id: str,
        max_new_tokens: int,
        side: str = "both",
        prev_hash: str | None = None,
    ) -> dict[str, Any]:
        if task_kind == "sql_exec":
            tid = task_id if task_id in SQL_PRESET_OPS else "dept_budget_rollup.sql"
            preset = SQL_PRESET_OPS[tid]
            task_name = preset["name"]
            prompt = (
                "Write a single SQLite SELECT query to answer the question below.\n"
                "Return ONLY the SQL query inside a ```sql ... ``` code block.\n\n"
                f"Schema:\n{preset['schema']}\n\nQuestion:\n{preset['question']}"
            )
            max_tok = min(max_new_tokens, 384)
        elif task_kind == "python_pytest":
            tid = task_id if task_id in PYTHON_PRESET_OPS else "weighted_interval_dp.py"
            preset = PYTHON_PRESET_OPS[tid]
            task_name = preset["name"]
            prompt = (
                "Write a clean, correct Python implementation solving the task below.\n"
                "Return ONLY a single ```python ... ``` code block.\n\n"
                f"Task: {preset['name']}\nTests to pass:\n```python\n{preset['tests']}\n```"
            )
            max_tok = min(max_new_tokens, 512)
        else:
            task_kind = "triton_kernel"
            tid = task_id if task_id in self.kernel_tasks else "k02_rmsnorm_silu_mul"
            if tid not in self.kernel_tasks:
                tid = next(iter(self.kernel_tasks))
            item = self.kernel_tasks[tid]
            task_name = tid
            prompt = (
                "Write a faster GPU implementation of the reference PyTorch function below for NVIDIA GPU (CUDA/Triton or fused PyTorch).\n"
                f"Your function MUST have the exact signature `{item['signature']}` and match the reference numerically across both normal and large-magnitude inputs.\n"
                "Return ONLY a single ```python ... ``` code block containing all necessary imports and `kernel_fn`.\n\n"
                f"Reference:\n```python\n{item['ref_code'].strip()}\n```"
            )
            max_tok = min(max(max_new_tokens, 256), 1024)

        all_targets = (
            ("base", False, "Inkling-2-Mini (4B Base)"),
            ("nullspace", True, "NullSpaceEchelon RLVR-v3 (4B, beta_KL=0)"),
        )
        targets = tuple(t for t in all_targets if side == "both" or t[0] == side)
        if not targets:
            targets = all_targets

        sides: dict[str, dict[str, Any]] = {}
        chain_head = prev_hash or LEDGER_HEAD
        for key, use_adapter, model_label in targets:
            gen = self._generate_one(prompt, use_adapter=use_adapter, max_new_tokens=max_tok)
            if task_kind == "sql_exec":
                verdict = _verify_sql_sync(tid, gen["text"], f"@{key}", model_label, chain_head)
                code = _extract_code(gen["text"])
            elif task_kind == "python_pytest":
                verdict = _verify_python_sync(tid, gen["text"], f"@{key}", model_label, chain_head)
                code = _extract_code(gen["text"])
            else:
                code = _extract_kernel_fn_code(gen["text"])
                item = self.kernel_tasks[tid]
                g = _grade_kernel_fn_subprocess(item["ref_code"], item["inputs_code"], item.get("scales", [1.0]), code)
                verdict = {
                    "ok": True,
                    "task_kind": "triton_kernel",
                    "safety_clean": True,
                    "op_id": tid,
                    "solver": f"@{key}",
                    "model": model_label,
                    "gpu": self.gpu_name,
                    "correct": bool(g.get("correct", False)),
                    "fast": bool(g.get("fast", False)),
                    "has_triton": "@triton.jit" in code or "triton.language" in code,
                    "speedup": float(g.get("speedup", 0.0)),
                    "eager_ms": g.get("eager_ms"),
                    "candidate_ms": g.get("candidate_ms"),
                    "max_abs_err": g.get("max_err"),
                    "error": g.get("error"),
                }
                verdict["receipt"] = _sign_receipt(verdict, chain_head, task_kind="triton_kernel")
            chain_head = verdict["receipt"]["entry_hash"]
            sides[key] = {
                **verdict,
                "code": code[:6000],
                "n_tok": gen["n_tok"],
                "truncated": gen["truncated"],
                "gen_ms": gen["gen_ms"],
            }

        winner = None
        if "nullspace" in sides and "base" in sides:
            ns_score = (1 if sides["nullspace"]["correct"] else 0, float(sides["nullspace"].get("speedup", 0.0)))
            bs_score = (1 if sides["base"]["correct"] else 0, float(sides["base"].get("speedup", 0.0)))
            winner = "nullspace" if ns_score > bs_score else ("base" if bs_score > ns_score else "tie")

        return {
            "ok": True,
            "gpu": self.gpu_name,
            "task_kind": task_kind,
            "task_id": tid,
            "task_name": task_name,
            "base": sides.get("base"),
            "nullspace": sides.get("nullspace"),
            "winner": winner,
        }

    @modal.asgi_app()
    def battle_app(self):
        import asyncio  # noqa: PLC0415

        from starlette.applications import Starlette  # noqa: PLC0415
        from starlette.middleware.cors import CORSMiddleware  # noqa: PLC0415
        from starlette.responses import JSONResponse, StreamingResponse  # noqa: PLC0415
        from starlette.routing import Route  # noqa: PLC0415

        async def health(_request):
            return JSONResponse(
                {
                    "status": "ok",
                    "gpu": self.gpu_name,
                    "base_model": BASE_MODEL_ID,
                    "adapter": ADAPTER_MODEL_ID,
                    "kernel_tasks": list(self.kernel_tasks.keys()),
                    "sql_tasks": list(SQL_PRESET_OPS.keys()),
                    "python_tasks": list(PYTHON_PRESET_OPS.keys()),
                }
            )

        async def battle(request):
            payload = await request.json()
            task_kind = str(payload.get("task_kind") or "triton_kernel").strip().lower()
            task_id = str(payload.get("task_id") or "")
            max_new_tokens = int(payload.get("max_new_tokens") or 512)
            side = str(payload.get("side") or "both").strip().lower()
            prev_hash = payload.get("prev_hash")
            return JSONResponse(self._run_battle(task_kind, task_id, max_new_tokens, side=side, prev_hash=prev_hash))

        async def battle_stream(request):
            payload = await request.json()
            task_kind = str(payload.get("task_kind") or "triton_kernel").strip().lower()
            task_id = str(payload.get("task_id") or "")
            max_new_tokens = int(payload.get("max_new_tokens") or 640)
            side = str(payload.get("side") or "both").strip().lower()
            prev_hash = payload.get("prev_hash")

            async def event_gen():
                t0 = time.perf_counter()
                yield f"data: {json.dumps({'event': 'started', 'gpu': self.gpu_name, 'side': side, 'task_kind': task_kind, 'task_id': task_id})}\n\n"
                task = asyncio.create_task(
                    asyncio.to_thread(self._run_battle, task_kind, task_id, max_new_tokens, side, prev_hash)
                )
                while not task.done():
                    try:
                        await asyncio.wait_for(asyncio.shield(task), timeout=5.0)
                    except TimeoutError:
                        yield f"data: {json.dumps({'event': 'heartbeat', 'elapsed_s': round(time.perf_counter() - t0, 1), 'side': side})}\n\n"
                try:
                    res = task.result()
                    yield f"data: {json.dumps({'event': 'result', 'payload': res})}\n\n"
                except Exception as exc:
                    yield f"data: {json.dumps({'event': 'error', 'error': f'{type(exc).__name__}: {exc}'})}\n\n"

            return StreamingResponse(
                event_gen(),
                media_type="text/event-stream",
                headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
            )

        api = Starlette(
            routes=[
                Route("/health", health, methods=["GET"]),
                Route("/battle", battle, methods=["POST"]),
                Route("/battle/stream", battle_stream, methods=["POST"]),
            ]
        )
        api.add_middleware(
            CORSMiddleware,
            allow_origins=["*"],
            allow_credentials=False,
            allow_methods=["*"],
            allow_headers=["*"],
        )
        return api
