#!/usr/bin/env python
"""Unit tests for NullSpaceEchelon: right-nullspace preservation, 3-pass looped-layer activation capture,
spectral scaling, and Halo optimizer registry integration."""

import tempfile
from pathlib import Path

import pytest
import torch
import torch.nn as nn
from transformers import TrainingArguments

from halo.optimizers.nullspace_echelon import (
    NullSpaceEchelon,
    build_nullspace_echelon_optimizer,
    capture_looped_replay_basis,
    load_replay_basis,
    nullspace_echelon_optimizer_from_args,
    save_replay_basis,
)
from halo.optimizers.registry import NAMED_OPTIMIZER_BUILDERS, register_custom_optimizers


class _LoopedBlockModel(nn.Module):
    """Minimal model mirroring Inkling-2-Mini's 3-pass looped layers (distinct input distributions per pass)."""

    def __init__(self, dim: int = 32, lora_r: int = 8):
        super().__init__()
        self.lora_A = nn.Linear(dim, lora_r, bias=False)
        self.lora_B = nn.Linear(lora_r, dim, bias=False)
        self.shift = nn.Parameter(torch.randn(3, dim))
        self.head = nn.Linear(dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        for loop_idx in range(3):
            h = h + self.lora_B(self.lora_A(h + self.shift[loop_idx]))
        return self.head(h)


def test_right_nullspace_exact_preservation_on_lora_and_dense():
    torch.manual_seed(0)
    layer = nn.Linear(64, 16, bias=False)
    x_replay = torch.randn(12, 64)
    y_before = layer(x_replay).detach().clone()

    q, _ = torch.linalg.qr(x_replay.T, mode="reduced")  # (64, 12)
    opt = NullSpaceEchelon(layer.parameters(), lr=5e-2, weight_decay=0.0, rank=8)
    opt.set_nullspace_basis(layer.weight, q)

    for _ in range(5):
        opt.zero_grad()
        x_new = torch.randn(16, 64)
        loss = (layer(x_new) ** 2).mean()
        loss.backward()
        opt.step()

    y_after = layer(x_replay).detach()
    drift = (y_after - y_before).abs().max().item()
    assert drift < 1e-5, f"Replay output drifted by {drift:.3e} despite right-nullspace protection"


def test_looped_three_pass_capture_protects_all_passes():
    torch.manual_seed(42)
    model = _LoopedBlockModel(dim=32, lora_r=8)
    model.head.weight.requires_grad_(False)
    model.shift.requires_grad_(False)

    # Low-rank replay batch so all 3 looped passes span <= 9 dimensions out of 32.
    replay_x = torch.randn(2, 32)
    bases = capture_looped_replay_basis(
        model,
        [{"x": replay_x}],
        max_rank=16,
        energy_threshold=0.999999,
        target_module_pred=lambda name, m: name == "lora_A",
    )
    assert "lora_A.weight" in bases
    q_lora = bases["lora_A.weight"]
    # 3 looped passes * 2 samples -> rank > 2 proves passes 2 and 3 were accumulated.
    assert q_lora.shape[1] >= 4, f"Expected multi-pass basis rank >= 4, got {q_lora.shape}"

    with torch.no_grad():
        pass_inputs = []
        h = replay_x
        for loop_idx in range(3):
            inp = h + model.shift[loop_idx]
            pass_inputs.append(inp.clone())
            h = h + model.lora_B(model.lora_A(inp))
        before_outs = [model.lora_A(inp).clone() for inp in pass_inputs]

    opt = build_nullspace_echelon_optimizer(
        model,
        lr=1e-2,
        weight_decay=0.0,
        nullspace_bases_by_name={"lora_A.weight": q_lora},
    )
    # Train on new task data; freeze lora_B to isolate lora_A's exact nullspace guarantee across all 3 passes.
    model.lora_B.weight.requires_grad_(False)
    for _ in range(3):
        opt.zero_grad()
        loss = (model(torch.randn(8, 32)) ** 2).mean()
        loss.backward()
        opt.step()

    with torch.no_grad():
        for idx, (inp, before) in enumerate(zip(pass_inputs, before_outs, strict=True)):
            drift = (model.lora_A(inp) - before).abs().max().item()
            assert drift < 1e-4, f"Looped pass {idx} drifted by {drift:.3e}"


def test_registry_save_load_and_env_builder(monkeypatch):
    register_custom_optimizers()
    assert "nullspace_echelon" in NAMED_OPTIMIZER_BUILDERS

    torch.manual_seed(7)
    model = nn.Sequential(nn.Linear(32, 16), nn.Linear(16, 8))
    bases = capture_looped_replay_basis(model, [{"input": torch.randn(4, 32)}] if False else [])
    assert bases == {}

    q = torch.linalg.qr(torch.randn(32, 6), mode="reduced").Q
    with tempfile.TemporaryDirectory() as tmp:
        basis_file = save_replay_basis({"0.weight": q}, Path(tmp) / "replay_q.pt")
        loaded = load_replay_basis(basis_file)
        assert torch.allclose(loaded["0.weight"], q)

        monkeypatch.setenv("HALO_ECHELON_NULLSPACE_PATH", str(basis_file))
        monkeypatch.setenv("HALO_ECHELON_RANK", "8")
        args = TrainingArguments(output_dir=tmp, learning_rate=1e-3, weight_decay=0.01)
        opt = nullspace_echelon_optimizer_from_args(model, args, decay_parameters=["0.weight", "1.weight"])
        assert isinstance(opt, NullSpaceEchelon)
        assert len(opt.nullspace_bases) == 1
        assert opt.scalar_optimizer is not None

        # Step + state_dict round-trip
        out = model(torch.randn(4, 32)).sum()
        out.backward()
        opt.step()
        sd = opt.state_dict()
        opt.load_state_dict(sd)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
