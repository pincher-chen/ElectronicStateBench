# HamGNN-DM — density-matrix prediction on the shared HamGNN backbone

## Why not copy the whole HamGNN tree

The DFT density matrix `P(R)` has the *exact* block-sparse, equivariant
structure of the Hamiltonian `H(R)`: both are `NAO x NAO` matrices between
atomic orbitals, indexed by `[Rx, Ry, Rz, atom_i, atom_j]`. HamGNN's equivariant
backbone (`HamGNNConvE3`) and output head (`HamGNNPlusPlusOut`) therefore learn
`P(R)` with **no change to the 199-file core**. Copying the tree would only
duplicate maintenance. Instead this package holds the *genuinely DM-specific*
physics and reuses the shared backbone — which also matches the paper's
shared-backbone fairness protocol (any P-vs-H gap is attributable to the target,
not the architecture).

## What lives here

`dm_constraints.py` — differentiable penalties that H regression never needs:

| Constraint | Form | Function |
|------------|------|----------|
| Hermiticity | `P = Pᵀ` (onsite, real spin-1) | `hermitian_penalty` |
| Electron number | `Tr(P S) = Nₑ` (exact, all blocks) | `trace_electron_penalty` / `full_trace_ps` |
| Idempotency (insulator) | `P S P = P` (non-orthogonal basis) | `idempotency_penalty` |

`dm_constraint_loss(...)` combines the active terms via `DMConstraintConfig`.

**Validated on ground-truth DM** (`agm000999997`):
`|P-Pᵀ| ≈ 3e-22`, `|PSP-P| ≈ 8e-4` — i.e. real DFT density matrices satisfy
these constraints, confirming the encoding is physically correct.

### Electron count Tr(PS)=Ne

In a real-space, non-orthogonal basis with `S` Hermitian
(`S_ji(-R) = S_ij(R)ᵀ`), the trace of the matrix product collapses to the
Frobenius inner product over all stored blocks:

```
Ne = Tr(P S) = Σ_blocks ⟨P_block, S_block⟩  =  (P_packed * S_packed).sum()
```

`scripts/prepare_hamgnn_graph_cache.py` precomputes this from the ground-truth
DM and stores it as `data.n_electrons` (e.g. 23.10 / 86.35 / 241.43 for three
smoke samples). The training penalty compares the predicted `Tr(P̂ S)` against
this `Ne`. By default it uses the dimensionless **relative** residual
`((Tr-Ne)/Ne)²` (`relative=True`), which is O(1) and weight-stable across
systems with very different electron counts. Set `relative=False` for the raw
`(Tr-Ne)²` (scales as `Ne²`).

## Data path

DM graph caches are built by the shared builder with `--target dm`:

```bash
python scripts/prepare_hamgnn_graph_cache.py \
  --matrix-root .../smoke/matrix_dm \
  --split       .../lists/smoke/split.json \
  --out-dir     .../smoke/hamgnn_dm_graph \
  --target dm
```

This reads `rdm.npz` (instead of `rh.npz`) and stores the DM blocks in the
`hamiltonian` / `Hon` / `Hoff` fields, with overlap `S` preserved in `overlap` /
`Son` / `Soff` for the constraint terms.

The DM matrix tree itself comes from `scripts/merge_hcd_dm_into_matrix.py`, which
merges remote `output_DM0.npz` tarballs (in `HCD_DM/`) into the existing H/S
matrix tree.

## Smoke (hn38, 1× H100)

```bash
ssh hn38 'cd <ROOT> && bash jobs/hamgnn_dm_smoke_hn38.sh'
# config: configs/hamgnn_dm_smoke_hn38.yaml  (medium 2.9M backbone, 2 epochs)
```

**Result (2026-06-24):** 2.9M-param model, 48/8/8 split, 2 epochs, MAE loss
~1.5e-3 → 2.1e-3 stable; checkpoints written. End-to-end DM training path
verified.

## Constraints wired into training (done)

`dm_constraint_loss` is hooked into HamGNN's `Model.py` (`calculate_loss` →
`_dm_constraint_loss`), enabled via a `dm_constraints:` section in the YAML
(parsed in `main.py`). It is zero-impact for plain H training (optional import,
skipped when absent or `enabled: false`). Implemented for `batch_size=1` (the
HamGNN/SB standard); batched graphs are skipped because onsite blocks are not
contiguous when collated.

**Constrained smoke (hn38, 2 epochs, all three terms active):**

| term | train e0 → e1 | test |
|------|---------------|------|
| `dm_hermitian` | 0 → 0 | 0 (enforced by equivariant head + `symmetrize`) |
| `dm_idempotency` `\|PSP-P\|` | 25.84 → 7.67 | 0.10 |
| `dm_trace` `((Tr(PS)-Ne)/Ne)²` | 11.29 → 3.44 | 0.82 |

All terms decrease — the constraints actively steer the model. The relative
trace residual stays O(1) and no longer dominates `total_loss` (0.42 train /
0.085 test), unlike the raw `(Tr-Ne)²` form which reached ~10⁴.

Config: `configs/hamgnn_dm_constrained_smoke_hn38.yaml`
(`hermitian: 0.1, idempotency: 0.01, trace: 0.1`).

Recommended schedule for production: Hermitian (free) → trace (normalized) →
idempotency last (hardest, open-problem; keep weight small or use McWeeny
purification at inference instead of a hard training constraint).
