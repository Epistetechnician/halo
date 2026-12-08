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
import sys
import tempfile
import time
from typing import Any

import modal

app = modal.App("nullspace-arena-verifier")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "fastapi[standard]>=0.115.0",
        "pydantic>=2.7.0",
        "torch==2.5.1",
        "triton==3.1.0",
    )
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
    m = re.search(r"```(?:python)?\s*\n(.*?)```", raw, re.DOTALL)
    return m.group(1).strip() if m else raw.strip()


def _sign_receipt(payload: dict[str, Any], prev_hash: str) -> dict[str, Any]:
    canonical = json.dumps({"prev_hash": prev_hash, "payload": payload}, sort_keys=True, separators=(",", ":"))
    entry_hash = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return {
        "task_kind": "triton_kernel",
        "prev_hash": prev_hash,
        "entry_hash": entry_hash,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "oracle": "modal_l4_triton_verifier",
        "white_circle_policy": "clean" if payload.get("safety_clean") else "flagged",
    }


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
                    "ledger_head": LEDGER_HEAD,
                    "presets": list(PRESET_OPS.keys()),
                    "env": os.environ.get("MODAL_ENVIRONMENT", "main"),
                }
            )

        async def verify(request):
            payload = await request.json()
            res = self._benchmark_sync(
                op_id=str(payload.get("op_id") or "softmax.triton"),
                candidate_code=str(payload.get("code") or ""),
                ref_code_override=payload.get("ref_code"),
                solver=str(payload.get("solver") or "@guest-agent"),
                model_name=str(payload.get("model") or "custom-agent"),
                prev_hash=str(payload.get("prev_hash") or LEDGER_HEAD),
            )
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
