"""Physical-constraint penalties for density-matrix (DM) prediction.

These operate on HamGNN's packed block representation, where every onsite/edge
block is flattened to a fixed ``nao_max * nao_max`` vector and stacked as
``[onsite_blocks; offsite_blocks]`` (see scripts/prepare_hamgnn_graph_cache.py).

Constraints (all absent from plain Hamiltonian regression):

  Hermiticity      P_ij(R) = P_ji(-R)^T   -> for onsite R=0 blocks, P = P^T.
  Electron number  Tr(P S) = N_e.
  Idempotency      (insulator) P S P = P in the non-orthogonal basis.

For a first integration we provide cheap, differentiable surrogates that act on
the packed onsite blocks (the dominant contribution to all three quantities).
Off-site coupling via the inverse-edge map can be added later; the onsite
versions already give a usable training signal and a meaningful diagnostic.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


def _onsite_blocks(packed: torch.Tensor, n_onsite: int, nao_max: int) -> torch.Tensor:
    """Reshape the first ``n_onsite`` packed rows to (n_onsite, nao, nao)."""
    onsite = packed[:n_onsite]
    return onsite.reshape(n_onsite, nao_max, nao_max)


def hermitian_penalty(packed_pred: torch.Tensor, n_onsite: int, nao_max: int) -> torch.Tensor:
    """Mean |P - P^T| over predicted onsite blocks (real spin-1 case)."""
    blocks = _onsite_blocks(packed_pred, n_onsite, nao_max)
    return (blocks - blocks.transpose(-1, -2)).abs().mean()


def full_trace_ps(packed_pred: torch.Tensor, packed_overlap: torch.Tensor) -> torch.Tensor:
    """Tr(P S) = sum over all blocks of <P_block, S_block> (Frobenius).

    Exact electron count in a real-space non-orthogonal basis when S is
    Hermitian (S_ji(-R) = S_ij(R)^T), since then the trace of the matrix product
    collapses to the element-wise sum over all stored blocks.
    """
    return (packed_pred * packed_overlap).sum()


def trace_electron_penalty(
    packed_pred: torch.Tensor,
    packed_overlap: torch.Tensor,
    n_onsite: int,
    nao_max: int,
    n_electrons: torch.Tensor | float | None = None,
    full: bool = True,
    relative: bool = True,
) -> torch.Tensor:
    """Residual of Tr(P S) against the electron count Ne.

    ``full=True`` (default) uses the exact Tr(P S) over all blocks. If
    ``n_electrons`` is None it returns the absolute trace (a monitor rather than
    a residual). ``full=False`` falls back to the onsite-only approximation
    sum_i Tr(P_ii S_ii).

    ``relative=True`` (default) returns the dimensionless squared *relative*
    residual ``((Tr-Ne)/Ne)^2`` (O(1) scale, weight-stable across systems with
    very different electron counts). ``relative=False`` returns the raw squared
    residual ``(Tr-Ne)^2`` which scales as ``Ne^2``.
    """
    if full:
        tr = full_trace_ps(packed_pred, packed_overlap)
    else:
        p = _onsite_blocks(packed_pred, n_onsite, nao_max)
        s = _onsite_blocks(packed_overlap, n_onsite, nao_max)
        tr = torch.einsum("nij,nji->n", p, s).sum()
    if n_electrons is None:
        return tr.abs()
    ne = torch.as_tensor(n_electrons, dtype=tr.dtype, device=tr.device).sum()
    if relative:
        denom = ne.abs().clamp_min(1.0)
        return ((tr - ne) / denom) ** 2
    return (tr - ne) ** 2


def idempotency_penalty(
    packed_pred: torch.Tensor,
    packed_overlap: torch.Tensor,
    n_onsite: int,
    nao_max: int,
) -> torch.Tensor:
    """Mean |P S P - P| over onsite blocks (generalized idempotency).

    Exact only for an insulator at full band filling; used as a soft regularizer
    / diagnostic. For the non-orthogonal basis the idempotency condition is
    P S P = P (rather than P^2 = P).
    """
    p = _onsite_blocks(packed_pred, n_onsite, nao_max)
    s = _onsite_blocks(packed_overlap, n_onsite, nao_max)
    psp = torch.matmul(torch.matmul(p, s), p)
    return (psp - p).abs().mean()


def onsite_mae_penalty(
    packed_pred: torch.Tensor,
    packed_target: torch.Tensor,
    n_onsite: int,
    nao_max: int,
) -> torch.Tensor:
    """Mean absolute error on onsite density-matrix blocks."""
    p = _onsite_blocks(packed_pred, n_onsite, nao_max)
    t = _onsite_blocks(packed_target, n_onsite, nao_max)
    return (p - t).abs().mean()


def onsite_diag_mae_penalty(
    packed_pred: torch.Tensor,
    packed_target: torch.Tensor,
    n_onsite: int,
    nao_max: int,
) -> torch.Tensor:
    """Mean absolute error on onsite diagonal occupations."""
    p = _onsite_blocks(packed_pred, n_onsite, nao_max).diagonal(dim1=-2, dim2=-1)
    t = _onsite_blocks(packed_target, n_onsite, nao_max).diagonal(dim1=-2, dim2=-1)
    return (p - t).abs().mean()


@dataclass
class DMConstraintConfig:
    """Weights for the optional DM physical-constraint penalties."""

    hermitian: float = 0.0
    trace: float = 0.0
    idempotency: float = 0.0
    onsite: float = 0.0
    onsite_diag: float = 0.0
    enabled: bool = False

    def any_active(self) -> bool:
        return self.enabled and (
            self.hermitian > 0
            or self.trace > 0
            or self.idempotency > 0
            or self.onsite > 0
            or self.onsite_diag > 0
        )


def dm_constraint_loss(
    packed_pred: torch.Tensor,
    packed_overlap: torch.Tensor,
    n_onsite: int,
    nao_max: int,
    cfg: DMConstraintConfig,
    n_electrons: torch.Tensor | float | None = None,
    packed_target: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Weighted sum of active constraint penalties plus per-term diagnostics."""
    device = packed_pred.device
    total = torch.zeros((), device=device, dtype=packed_pred.dtype)
    terms: dict[str, torch.Tensor] = {}
    if not cfg.any_active():
        return total, terms
    if cfg.hermitian > 0:
        h = hermitian_penalty(packed_pred, n_onsite, nao_max)
        terms["dm_hermitian"] = h.detach()
        total = total + cfg.hermitian * h
    if cfg.trace > 0:
        t = trace_electron_penalty(packed_pred, packed_overlap, n_onsite, nao_max, n_electrons)
        terms["dm_trace"] = t.detach()
        total = total + cfg.trace * t
    if cfg.idempotency > 0:
        idem = idempotency_penalty(packed_pred, packed_overlap, n_onsite, nao_max)
        terms["dm_idempotency"] = idem.detach()
        total = total + cfg.idempotency * idem
    if packed_target is not None and cfg.onsite > 0:
        onsite = onsite_mae_penalty(packed_pred, packed_target, n_onsite, nao_max)
        terms["dm_onsite_mae"] = onsite.detach()
        total = total + cfg.onsite * onsite
    if packed_target is not None and cfg.onsite_diag > 0:
        diag = onsite_diag_mae_penalty(packed_pred, packed_target, n_onsite, nao_max)
        terms["dm_onsite_diag_mae"] = diag.detach()
        total = total + cfg.onsite_diag * diag
    return total, terms
