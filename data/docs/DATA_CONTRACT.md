# Data contract

## Raw layer: native ABACUS truth

| Logical source | Native payload | Role |
|---|---|---|
| `converged_h_s` | `output_HR0.npz`, `output_SR.npz`, `STRU.cif` | Converged H/S and structure |
| `converged_dm` | `output_DM0.npz` | Converged density matrix |
| `converged_charge_restart` | `Scf-Spinoff-H-CHARGE-DENSITY.restart` | Converged reciprocal-space charge density |
| `one_step_h` | one-step `output_HR0.npz` | H-delta initialization target |
| `one_step_dm` | one-step `output_DM0.npz` | DM-delta initialization target |
| `one_step_charge_restart` | one-step `CHARGE-DENSITY.restart` | Charge-difference initialization target |

The raw source directories are physically stored under `raw/abacus_original/`.
Nine validated converged-charge repairs have been integrated directly into the
canonical directory; displaced abnormal archives are retained under
`raw/quarantine/`. The former recovery bundle is retained only as provenance
metadata under `manifests/provenance/recovery_20260721/`.

Every one-step charge member must pass the ABACUS little-endian restart
contract: reciprocal-lattice values use IEEE-754 float64 (`<f8`) and `rho(G)`
uses complex128 (`<c16`). Record markers, exact file length, finite values, and
per-member SHA-256 are checked during DM/charge shard separation.

## Stage-1 sample archive

Each `<material_id>.tar.gz` contains:

```text
<id>/output_HR0.npz
<id>/output_SR.npz
<id>/output_DM0.npz
<id>/OUT.Scf-Spinoff-H/Scf-Spinoff-H-CHARGE-DENSITY.restart
<id>/OUT.Scf-Spinoff-H/STRU.cif
<id>/OUT.Scf-Spinoff-H/chg.cube.header
<id>/OUT.Scf-Spinoff-H/charge_grid.json
<id>/provenance.json
```

`chg.cube.header` is the exact original header through the atom records.
`charge_grid.json` stores origin, FFT-grid shape, voxel vectors and atom-header
information. No printed cube density values are included.

Archives are deterministic: member order, owner fields, mode and timestamps are
fixed; payload hashes are embedded in `provenance.json`.

## Split contract

The aligned full split remains the source split at:

`processed/legacy_hcd_processed/lists/full/split.json`

The dataset name uses “43K” as the rounded corpus scale. Raw directories contain
43,913 archives; the historically aligned processed set contains 43,851 valid
samples. Exact counts must always be reported from the relevant manifest rather
than inferred from the dataset name.

For one-step DM and charge, the requested list contains 43,851 IDs. The remote
combined package contains 43,818 paired samples; two recovered frozen-test IDs
raise the canonical total to 43,820, leaving 31 IDs in `missing_samples.txt`.

## Full multitask-ready contract

`processed/multitask_ready_v1` is the selected full converged-target layer for
future joint H/rho/DM models. Its 43,851 IDs must exactly equal the aligned full
split. Each ID has one operator directory with `rh.npz`, `rs.npz`, `rdm.npz`
and structure/basis metadata, plus one restart-derived `<id>.cube`.

The operator NPZ blocks are symmetrized: every `(i,j,R)` block must have the
transpose counterpart `(j,i,-R)`. Charge cubes must originate from the binary
ABACUS restart, not from the low-precision historical printed cube. Symbolic
links and duplicate HDF5 matrices are forbidden in this layer.

The historical 102-ID ElectraFI blacklist is a task-specific quality mask; it
is retained as metadata and does not remove samples from this full contract.
