"""HamGNN-DM: density-matrix prediction on the shared HamGNN backbone.

Rationale
---------
The DFT density matrix P(R) shares the *exact* block-sparse, equivariant
structure of the Hamiltonian H(R) (both are NAO x NAO matrices between atomic
orbitals on edges/onsites). HamGNN's equivariant backbone + `HamGNNPlusPlusOut`
head therefore predict P(R) with no change to the 199-file core: we only point
the data loader at DM graph caches (built with `--target dm`).

What is genuinely DM-specific lives here:
  * `dm_constraints` — physically-motivated penalties that H prediction does
    not need: Hermiticity, electron-number conservation Tr(PS)=Ne, and
    (insulator) idempotency P S P = P in the non-orthogonal basis.

The backbone is intentionally shared with HamGNN/SB so that any accuracy gap is
attributable to the *target* (P vs H), matching the paper's shared-backbone
fairness protocol rather than to a different architecture.
"""

from .dm_constraints import (
    hermitian_penalty,
    trace_electron_penalty,
    full_trace_ps,
    idempotency_penalty,
    DMConstraintConfig,
    dm_constraint_loss,
)

__all__ = [
    "hermitian_penalty",
    "trace_electron_penalty",
    "full_trace_ps",
    "idempotency_penalty",
    "DMConstraintConfig",
    "dm_constraint_loss",
]
