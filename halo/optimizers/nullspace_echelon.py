"""NullSpaceEchelon optimizer: pre-polar right-nullspace projection over replay activations combined with
bi-orthogonal rank-r spectral normalization, plus multi-pass activation basis capture for looped MoE layers."""

import contextlib
import logging
import math
from collections.abc import Collection, Iterable, Sequence
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from halo.env import env_float, env_int, env_str
from halo.models.introspection.module_tree import embedding_module
from halo.models.introspection.param_roles import EMBEDDING_HEAD_MARKERS
from halo.optimizers.param_groups import decay_groups
from halo.runtime.dtensor import to_local
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

DEFAULT_ECHELON_RANK = 16
DEFAULT_ECHELON_POWER_ITERS = 3
DEFAULT_ECHELON_MOMENTUM = 0.95
DEFAULT_SCALAR_BETAS: tuple[float, float] = (0.9, 0.95)
_EPS = 1e-7


def _is_embedding_or_head(name: str) -> bool:
    return any(marker in name for marker in EMBEDDING_HEAD_MARKERS) or not {"shared", "head"}.isdisjoint(
        name.split(".")
    )


def _embedding_and_head_param_ids(model: nn.Module) -> set[int]:
    targets: list[nn.Module] = []
    for which in ("input", "output"):
        with contextlib.suppress(AttributeError, NotImplementedError):
            module = embedding_module(model, which)
            if isinstance(module, nn.Module):
                targets.append(module)
    for attr in ("score", "classifier"):
        module = getattr(model, attr, None)
        if isinstance(module, nn.Module):
            targets.append(module)
    return {id(p) for module in targets for p in module.parameters(recurse=True)}


def _project_right_nullspace(matrix: torch.Tensor, basis: torch.Tensor) -> torch.Tensor:
    """Remove components along columns of orthonormal ``basis`` (in_features, k) in fp32."""
    orig_dtype = matrix.dtype
    m32 = matrix.float()
    q32 = basis.to(device=matrix.device, dtype=torch.float32)
    projected = m32 - (m32 @ q32) @ q32.T
    return projected.to(orig_dtype)


def _estimate_spectral_norm(
    matrix: torch.Tensor,
    v_init: torch.Tensor | None = None,
    power_iters: int = 3,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Power iteration spectral norm estimate for 2D ``matrix``; returns ``(sigma, v_new)``."""
    m32 = matrix.float()
    v = v_init.to(device=matrix.device, dtype=torch.float32) if v_init is not None else torch.randn(
        m32.shape[1], device=matrix.device, dtype=torch.float32
    )
    v = v / (v.norm() + _EPS)
    for _ in range(max(1, power_iters)):
        u = m32 @ v
        u = u / (u.norm() + _EPS)
        v = m32.T @ u
        v = v / (v.norm() + _EPS)
    sigma = (m32 @ v).norm().clamp_min(_EPS)
    return sigma, v.detach()


def biorth_echelon_update(
    matrix: torch.Tensor,
    *,
    rank: int = DEFAULT_ECHELON_RANK,
    v_prev: torch.Tensor | None = None,
    power_iters: int = DEFAULT_ECHELON_POWER_ITERS,
    q_right: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute a bi-orthogonal Echelon update for a 2D tensor with optional right-nullspace projection."""
    orig_dtype = matrix.dtype
    m32 = matrix.float()
    if q_right is not None:
        m32 = _project_right_nullspace(m32, q_right)

    rows, cols = m32.shape
    eff_rank = min(rank, rows, cols)
    if eff_rank <= 0 or float(m32.norm().item()) <= _EPS:
        return torch.zeros_like(matrix), torch.zeros(cols, device=matrix.device, dtype=torch.float32)

    # Exact thin polar factor when rank covers min(rows, cols) (common for LoRA A/B matrices).
    if eff_rank >= min(rows, cols):
        u_svd, _, vh_svd = torch.linalg.svd(m32, full_matrices=False)
        step = u_svd @ vh_svd
        v_new = vh_svd[0].detach()
    else:
        omega = torch.randn(cols, eff_rank, device=matrix.device, dtype=torch.float32)
        y = m32 @ omega
        q_col, _ = torch.linalg.qr(y, mode="reduced")
        b = q_col.T @ m32
        u_b, _, vh_b = torch.linalg.svd(b, full_matrices=False)
        p_head = (q_col @ u_b) @ vh_b

        # Bi-orthogonal tail deflation: remove both column and row projections of the head subspace.
        r_col = m32 - q_col @ b
        r_bi = r_col - (r_col @ vh_b.T) @ vh_b
        sigma_tail, v_new = _estimate_spectral_norm(r_bi, v_init=v_prev, power_iters=power_iters)
        step = p_head + r_bi / sigma_tail

    if q_right is not None:
        step = _project_right_nullspace(step, q_right)

    scale = math.sqrt(max(rows, cols) / max(1, min(rows, cols)))
    return (step * scale).to(orig_dtype), v_new


class NullSpaceEchelon(torch.optim.Optimizer):
    """Bi-orthogonal Echelon optimizer with pre-polar replay nullspace projection and an internal AdamW scalar leg."""

    def __init__(
        self,
        params,
        *,
        lr: float = 1e-4,
        weight_decay: float = 0.01,
        momentum: float = DEFAULT_ECHELON_MOMENTUM,
        rank: int = DEFAULT_ECHELON_RANK,
        power_iters: int = DEFAULT_ECHELON_POWER_ITERS,
        nullspace_bases: dict[int, torch.Tensor] | None = None,
        scalar_optimizer: torch.optim.Optimizer | None = None,
    ):
        defaults = {
            "lr": lr,
            "weight_decay": weight_decay,
            "momentum": momentum,
            "rank": rank,
            "power_iters": power_iters,
        }
        super().__init__(params, defaults)
        self.nullspace_bases: dict[int, torch.Tensor] = nullspace_bases or {}
        self.scalar_optimizer = scalar_optimizer

    def set_nullspace_basis(self, param: torch.nn.Parameter, basis: torch.Tensor) -> None:
        """Bind an orthonormal basis ``(in_features, k)`` to protect ``param``'s right-nullspace."""
        if basis.ndim == 2 and param.ndim == 2 and basis.shape[1] >= param.shape[1]:
            return
        self.nullspace_bases[id(param)] = basis.detach().to(dtype=torch.float32)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        if self.scalar_optimizer is not None:
            # Mirror outer scheduler LR changes into the internal scalar leg.
            outer_lr = self.param_groups[0]["lr"] if self.param_groups else None
            if outer_lr is not None:
                for sg in self.scalar_optimizer.param_groups:
                    sg["lr"] = outer_lr
            self.scalar_optimizer.step()

        for group in self.param_groups:
            lr = group["lr"]
            wd = group["weight_decay"]
            mu = group["momentum"]
            rank = group["rank"]
            power_iters = group["power_iters"]

            for param in group["params"]:
                if param.grad is None:
                    continue
                grad = to_local(param.grad)
                data = to_local(param.data)
                state = self.state[param]

                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(grad)
                buf = state["momentum_buffer"]
                buf.mul_(mu).add_(grad)
                update_in = grad.add(buf, alpha=mu)

                q_right = self.nullspace_bases.get(id(param))

                if update_in.ndim == 2:
                    step_tensor, v_new = biorth_echelon_update(
                        update_in,
                        rank=rank,
                        v_prev=state.get("v"),
                        power_iters=power_iters,
                        q_right=q_right,
                    )
                    state["v"] = v_new
                elif update_in.ndim == 3:
                    slices = []
                    for idx in range(update_in.shape[0]):
                        q_slice = q_right[idx] if (q_right is not None and q_right.ndim == 3) else q_right
                        s_i, _ = biorth_echelon_update(
                            update_in[idx],
                            rank=rank,
                            power_iters=power_iters,
                            q_right=q_slice,
                        )
                        slices.append(s_i)
                    step_tensor = torch.stack(slices, dim=0)
                else:
                    step_tensor = update_in / (update_in.norm() + _EPS)

                if wd != 0.0:
                    data.mul_(1.0 - lr * wd)
                data.add_(step_tensor, alpha=-lr)

        return loss

    def zero_grad(self, set_to_none: bool = True) -> None:
        super().zero_grad(set_to_none=set_to_none)
        if self.scalar_optimizer is not None:
            self.scalar_optimizer.zero_grad(set_to_none=set_to_none)

    def state_dict(self) -> dict[str, Any]:
        sd = super().state_dict()
        if self.scalar_optimizer is not None:
            sd["scalar_optimizer"] = self.scalar_optimizer.state_dict()
        return sd

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        sd = dict(state_dict)
        scalar_sd = sd.pop("scalar_optimizer", None)
        super().load_state_dict(sd)
        if self.scalar_optimizer is not None and scalar_sd is not None:
            self.scalar_optimizer.load_state_dict(scalar_sd)


@torch.no_grad()
def capture_looped_replay_basis(
    model: nn.Module,
    batches: Iterable[dict[str, torch.Tensor]],
    *,
    max_rank: int = 64,
    energy_threshold: float = 0.999,
    target_module_pred=None,
) -> dict[str, torch.Tensor]:
    """Capture orthonormal input-activation bases ``Q`` across ALL forward passes of hooked linear modules,
    including repeated passes of looped layers (e.g. Inkling-2-Mini layers 6-17).

    Returns a dict keyed by ``<module_name>.weight`` with orthonormal tensors of shape ``(in_features, k)``.
    """
    grams: dict[str, torch.Tensor] = {}
    pass_counts: dict[str, int] = {}
    handles: list[Any] = []

    def _default_pred(name: str, module: nn.Module) -> bool:
        return isinstance(module, nn.Linear) and module.weight.requires_grad

    pred = target_module_pred or _default_pred

    eigh_device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

    def _make_hook(param_key: str):
        def _hook(_mod: nn.Module, inputs: tuple[torch.Tensor, ...]) -> None:
            if not inputs or not isinstance(inputs[0], torch.Tensor):
                return
            x_raw = inputs[0].detach().reshape(-1, inputs[0].shape[-1])
            if x_raw.is_cuda:
                xf = x_raw.to(dtype=torch.float32)
                gram_batch = (xf.T @ xf).to(dtype=torch.float64, device="cpu")
            else:
                xd = x_raw.to(dtype=torch.float64, device="cpu")
                gram_batch = xd.T @ xd
            if param_key not in grams:
                grams[param_key] = gram_batch
                pass_counts[param_key] = 1
            else:
                grams[param_key].add_(gram_batch)
                pass_counts[param_key] += 1

        return _hook

    for mod_name, module in model.named_modules():
        if pred(mod_name, module):
            param_key = f"{mod_name}.weight" if mod_name else "weight"
            handles.append(module.register_forward_pre_hook(_make_hook(param_key)))

    was_training = model.training
    model.eval()
    try:
        for batch in batches:
            model(**batch)
    finally:
        for h in handles:
            h.remove()
        if was_training:
            model.train()

    bases: dict[str, torch.Tensor] = {}
    for param_key, gram in grams.items():
        eigvals, eigvecs = torch.linalg.eigh(gram.to(device=eigh_device))
        eigvals = eigvals.flip(0).clamp_min(0.0)
        eigvecs = eigvecs.flip(1)
        total = eigvals.sum()
        if total <= 0:
            continue
        cum = torch.cumsum(eigvals, dim=0) / total
        k_energy = int((cum < energy_threshold).sum().item()) + 1
        k = min(max_rank, k_energy, eigvecs.shape[1])
        bases[param_key] = eigvecs[:, :k].to(dtype=torch.float32, device="cpu").contiguous()

    if is_global_main_process():
        max_passes = max(pass_counts.values(), default=0)
        logger.info(
            f"Captured replay nullspace bases for {len(bases)} parameters (max forward passes per module: {max_passes})"
        )
    return bases



def mask_lora_slack(
    model: nn.Module,
    slack_rank: int,
) -> tuple[int, dict[str, torch.Tensor]]:
    """Temporarily zero the trailing ``slack_rank`` LoRA latent channels before replay-basis capture.

    Returns the number of adapted modules and the original trailing rows of every LoRA A matrix.
    Call ``activate_lora_slack`` after capture to restore those rows in the orthogonal complement of
    the captured replay basis. With slack_rank == the pilot-validated 6 of rank 8, only ~25% of
    channels are protected and 75% stay free to learn.
    """
    if slack_rank < 0:
        raise ValueError(f"slack_rank must be nonnegative, got {slack_rank}")
    if slack_rank == 0:
        return 0, {}
    params = dict(model.named_parameters())
    originals: dict[str, torch.Tensor] = {}
    count = 0
    for name, param in params.items():
        if ".lora_A." not in name or not name.endswith(".weight"):
            continue
        rank = param.shape[0]
        if slack_rank >= rank:
            raise ValueError(f"LoRA slack rank {slack_rank} must be smaller than LoRA rank {rank} for '{name}'")
        b_name = name.replace(".lora_A.", ".lora_B.", 1)
        b_param = params.get(b_name)
        if b_param is None:
            raise ValueError(f"Missing LoRA B parameter '{b_name}' for '{name}'")
        if b_param.shape[1] != rank:
            raise ValueError(f"LoRA B parameter '{b_name}' has input width {b_param.shape[1]}, expected {rank}")
        originals[name] = param[-slack_rank:].detach().clone()
        with torch.no_grad():
            param[-slack_rank:, :] = 0
            b_param[:, -slack_rank:] = 0
        count += 1
    return count, originals


def activate_lora_slack(
    model: nn.Module,
    slack_rows: dict[str, torch.Tensor],
    nullspace_bases_by_name: dict[str, torch.Tensor],
) -> int:
    """Restore masked slack rows in the orthogonal complement of each replay-input basis.

    Restored rows keep their original row norms (the renormalization fixes the attenuation flaw found
    in the sqlnull pilot), while the matching columns of LoRA B stay zero. The initial BA product
    therefore remains exactly zero, slack channels have live gradients, and replay activations do not
    initially occupy those channels. Basis keys must match the lora_A parameter names, which holds
    when capture hooks fire on peft's LoRA A Linear modules.
    """
    params = dict(model.named_parameters())
    count = 0
    for name, original in slack_rows.items():
        param = params.get(name)
        if param is None:
            raise ValueError(f"Missing LoRA A parameter '{name}' while activating slack ranks")
        b_name = name.replace(".lora_A.", ".lora_B.", 1)
        b_param = params.get(b_name)
        if b_param is None:
            raise ValueError(f"Missing LoRA B parameter '{b_name}' for '{name}'")
        if name not in nullspace_bases_by_name:
            raise ValueError(f"Missing replay basis for '{name}' while activating slack ranks")
        rows = original.detach().to(device="cpu", dtype=torch.float32)
        basis = nullspace_bases_by_name[name]
        if basis.shape[0] != rows.shape[1]:
            raise ValueError(
                f"Replay basis for '{name}' has rows={basis.shape[0]}, expected in_features={rows.shape[1]}"
            )
        if basis.numel():
            q = basis.to(device="cpu", dtype=torch.float32)
            projected = rows - (rows @ q) @ q.T
        else:
            projected = rows.clone()
        original_norm = rows.norm(dim=1, keepdim=True)
        projected_norm = projected.norm(dim=1, keepdim=True)
        scale = original_norm / projected_norm.clamp_min(1e-12)
        projected = torch.where(projected_norm > 1e-12, projected * scale, projected)
        slack_rank = rows.shape[0]
        with torch.no_grad():
            param[-slack_rank:, :] = projected.to(device=param.device, dtype=param.dtype)
            b_param[:, -slack_rank:] = 0
        count += 1
    return count


def capture_basis_with_slack(
    model: nn.Module,
    batches: Iterable[dict[str, torch.Tensor]],
    *,
    slack_rank: int = 0,
    max_rank: int = 64,
    energy_threshold: float = 0.999,
    target_module_pred=None,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """One-shot lifecycle: mask slack channels, capture the replay basis, reactivate slack orthogonally.

    Nothing in Halo's training loop calls ``capture_looped_replay_basis`` itself; this is the intended
    entry point for the LoRA continual-learning recipe. Run it once on heldout replay batches before the
    first optimizer step, then pass the returned bases to ``build_nullspace_echelon_optimizer`` (or save
    them and point HALO_ECHELON_NULLSPACE_PATH at the file).
    """
    slack_modules = 0
    slack_rows: dict[str, torch.Tensor] = {}
    if slack_rank:
        slack_modules, slack_rows = mask_lora_slack(model, slack_rank)
    bases = capture_looped_replay_basis(
        model, batches, max_rank=max_rank, energy_threshold=energy_threshold, target_module_pred=target_module_pred
    )
    activated = 0
    if slack_rows:
        missing = sorted(set(slack_rows) - set(bases))
        if missing:
            raise ValueError(f"Replay capture missed trainable LoRA weights needed for slack: {missing[:5]}")
        activated = activate_lora_slack(model, slack_rows, bases)
    report = {"slack_modules": slack_modules, "slack_activated": activated, "captured_bases": len(bases)}
    if is_global_main_process():
        logger.info(f"capture_basis_with_slack: {report}")
    return bases, report

def save_replay_basis(bases: dict[str, torch.Tensor], path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({k: v.cpu() for k, v in bases.items()}, out)
    return out


def load_replay_basis(path: str | Path) -> dict[str, torch.Tensor]:
    raw = torch.load(Path(path), map_location="cpu", weights_only=True)
    if not isinstance(raw, dict):
        raise ValueError(f"Expected dict of parameter_name -> basis tensor in {path}, got {type(raw).__name__}")
    return {str(k): v.to(dtype=torch.float32) for k, v in raw.items()}


def build_nullspace_echelon_optimizer(
    model: nn.Module,
    *,
    lr: float = 1e-4,
    weight_decay: float = 0.01,
    momentum: float = DEFAULT_ECHELON_MOMENTUM,
    rank: int = DEFAULT_ECHELON_RANK,
    power_iters: int = DEFAULT_ECHELON_POWER_ITERS,
    scalar_betas: tuple[float, float] = DEFAULT_SCALAR_BETAS,
    scalar_eps: float = 1e-8,
    decay_parameters: Collection[str] | None = None,
    nullspace_bases_by_name: dict[str, torch.Tensor] | None = None,
) -> NullSpaceEchelon:
    emb_ids = _embedding_and_head_param_ids(model)

    matrix_named: list[tuple[str, nn.Parameter]] = []
    scalar_named: list[tuple[str, nn.Parameter]] = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim >= 2 and id(param) not in emb_ids and not _is_embedding_or_head(name):
            matrix_named.append((name, param))
        else:
            scalar_named.append((name, param))

    scalar_optimizer = None
    if scalar_named:
        scalar_groups = decay_groups(scalar_named, decay_parameters, weight_decay)
        scalar_optimizer = torch.optim.AdamW(
            scalar_groups,
            lr=lr,
            betas=scalar_betas,
            eps=scalar_eps,
            weight_decay=weight_decay,
        )

    matrix_groups = decay_groups(matrix_named, decay_parameters, weight_decay)
    if not matrix_groups:
        raise ValueError("No 2D+ trainable parameters found for NullSpaceEchelon.")

    id_bases: dict[int, torch.Tensor] = {}
    if nullspace_bases_by_name:
        for name, param in matrix_named:
            if name in nullspace_bases_by_name:
                basis = nullspace_bases_by_name[name]
                if basis.shape[0] != param.shape[-1]:
                    raise ValueError(
                        f"Nullspace basis for '{name}' has rows={basis.shape[0]}, expected in_features={param.shape[-1]}"
                    )
                id_bases[id(param)] = basis

    return NullSpaceEchelon(
        params=matrix_groups,
        lr=lr,
        weight_decay=weight_decay,
        momentum=momentum,
        rank=rank,
        power_iters=power_iters,
        nullspace_bases=id_bases,
        scalar_optimizer=scalar_optimizer,
    )


def nullspace_echelon_optimizer_from_args(model: nn.Module, args: Any, decay_parameters: Sequence[str]):
    rank = env_int("HALO_ECHELON_RANK", DEFAULT_ECHELON_RANK)
    power_iters = env_int("HALO_ECHELON_POWER_ITERS", DEFAULT_ECHELON_POWER_ITERS)
    momentum = env_float("HALO_ECHELON_MOMENTUM", DEFAULT_ECHELON_MOMENTUM)
    basis_path = env_str("HALO_ECHELON_NULLSPACE_PATH", "")
    bases = load_replay_basis(basis_path) if basis_path else None

    optimizer = build_nullspace_echelon_optimizer(
        model,
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
        momentum=momentum,
        rank=rank,
        power_iters=power_iters,
        scalar_eps=args.adam_epsilon,
        decay_parameters=decay_parameters,
        nullspace_bases_by_name=bases,
    )
    if is_global_main_process():
        scalar = optimizer.scalar_optimizer
        scalar_count = sum(p.numel() for g in scalar.param_groups for p in g["params"]) if scalar is not None else 0
        echelon_count = sum(p.numel() for p in model.parameters() if p.requires_grad) - scalar_count
        logger.info(
            f"NullSpaceEchelon optimizer: {echelon_count / 1e6:.2f}M params (rank={rank}, "
            f"protected={len(optimizer.nullspace_bases)}), {scalar_count / 1e6:.2f}M params (AdamW scalar)"
        )
    return optimizer


def expand_nullspace_bases(
    bases_old: dict[str, torch.Tensor],
    bases_new: dict[str, torch.Tensor],
    max_rank: int | None = None,
    new_weight: float = 0.5,
) -> dict[str, torch.Tensor]:
    """Incremental subspace union ``Q_t = orth([Q_{t-1}, new_weight * Q_new])`` for lifelong continual RL.

    Protects both previously captured replay directions (e.g. general text/code) and newly mastered
    skill activations (e.g. prior RLVR round kernels) within a bounded column rank ``max_rank`` via
    weighted thin SVD (or QR when the union fits within ``max_rank``).
    """
    merged: dict[str, torch.Tensor] = {}
    all_keys = set(bases_old.keys()) | set(bases_new.keys())
    for key in all_keys:
        q_old = bases_old.get(key)
        q_new = bases_new.get(key)
        if q_old is None:
            merged[key] = q_new.detach().to(dtype=torch.float32)
            continue
        if q_new is None:
            merged[key] = q_old.detach().to(dtype=torch.float32)
            continue
        q1 = q_old.detach().to(dtype=torch.float32)
        q2 = q_new.detach().to(dtype=torch.float32, device=q1.device)
        if q1.shape[0] != q2.shape[0]:
            merged[key] = q1
            continue
        combo = torch.cat([q1, q2 * float(new_weight)], dim=1)
        target_rank = max_rank if max_rank is not None else min(combo.shape[0], combo.shape[1])
        target_rank = min(target_rank, combo.shape[0], combo.shape[1])
        if target_rank >= combo.shape[1]:
            q_orth, _ = torch.linalg.qr(combo, mode="reduced")
            merged[key] = q_orth[:, :target_rank].contiguous()
        else:
            u, _, _ = torch.linalg.svd(combo, full_matrices=False)
            merged[key] = u[:, :target_rank].contiguous()
    return merged
