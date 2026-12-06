"""CPU unit tests verifying Halo-native NullSpaceEchelon registration and trainer wiring."""

from types import SimpleNamespace

import torch
import torch.nn as nn

from halo.optimizers.nullspace_echelon import NullSpaceEchelon, expand_nullspace_bases
from halo.optimizers.registry import NAMED_OPTIMIZER_BUILDERS, register_custom_optimizers
from halo.trainers.construction.optimizer_selection import build_optimizer, resolve_bf16_optimizer


class _TinyLoRAModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.lora_a = nn.Linear(16, 4, bias=False)
        self.lora_b = nn.Linear(4, 16, bias=False)
        self.norm = nn.LayerNorm(16)

    def forward(self, x):
        return self.norm(x + self.lora_b(self.lora_a(x)))


def test_nullspace_echelon_registered_and_built_by_halo(tmp_path, monkeypatch):
    register_custom_optimizers()
    assert "nullspace_echelon" in NAMED_OPTIMIZER_BUILDERS

    model = _TinyLoRAModel()
    q = torch.linalg.qr(torch.randn(16, 4)).Q
    q_path = tmp_path / "replay_q.pt"
    torch.save({"lora_a.weight": q}, q_path)
    monkeypatch.setenv("HALO_ECHELON_NULLSPACE_PATH", str(q_path))
    monkeypatch.setenv("HALO_ECHELON_RANK", "4")

    args = SimpleNamespace(
        optim="nullspace_echelon",
        bf16=True,
        learning_rate=1e-3,
        weight_decay=0.0,
        adam_beta1=0.9,
        adam_beta2=0.95,
        adam_epsilon=1e-8,
    )
    cfg = SimpleNamespace(bf16_optimizer=None, fp32_non_ep_params=False)

    # bf16_optimizer must NOT hijack explicit optim="nullspace_echelon"
    assert resolve_bf16_optimizer(None, cfg, args, replicated_ddp=False) is False

    opt = build_optimizer(
        model,
        args,
        decay_parameters=["lora_a.weight", "lora_b.weight"],
        bf16_optimizer=False,
        config=cfg,
        has_ep_layers=False,
        get_optimizer_cls_and_kwargs=lambda a, m: (torch.optim.AdamW, {"lr": a.learning_rate}),
    )
    assert isinstance(opt, NullSpaceEchelon)
    assert id(model.lora_a.weight) in opt.nullspace_bases

    # Verify a nullspace-projected step leaves replay directions invariant
    x = torch.randn(2, 16)
    w_before = model.lora_a.weight.detach().clone()
    model(x).pow(2).mean().backward()
    opt.step()
    delta = model.lora_a.weight.detach() - w_before
    leak = (delta @ q).norm().item() / (delta.norm().item() + 1e-12)
    assert leak < 1e-4, f"Expected nullspace leakage < 1e-4, got {leak}"


def test_expand_nullspace_bases_preserves_old_and_new_subspaces():
    d = 32
    q_old = torch.linalg.qr(torch.randn(d, 4)).Q
    q_new = torch.linalg.qr(torch.randn(d, 4)).Q
    q_union = expand_nullspace_bases({"w": q_old}, {"w": q_new}, max_rank=8)["w"]

    assert q_union.shape == (d, 8)
    # Orthonormality: Q^T Q == I
    assert torch.allclose(q_union.T @ q_union, torch.eye(8), atol=1e-4)
    # Both old and new bases lie in span(Q_union)
    proj_old = q_union @ (q_union.T @ q_old)
    proj_new = q_union @ (q_union.T @ q_new)
    assert (q_old - proj_old).norm().item() < 1e-4
    assert (q_new - proj_new).norm().item() < 1e-4
