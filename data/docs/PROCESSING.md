# Processing workflow

## Stage 1: canonical, model-independent processing

Inputs:

- H/S and cube header from `raw/abacus_original/converged_h_s`
- converged DM from `raw/abacus_original/converged_dm`
- converged charge restart from `raw/abacus_original/converged_charge_restart`

Output:

- deterministic cube-free sample archives;
- `manifest.csv` with source/output sizes and output hashes;
- `summary.json`;
- validation CSV comparing restart reconstruction with the historical printed
  cube and confirming the exact FFT-grid shape.

The cube header is retained because the restart contains `rho(G)` and Miller
indices but does not independently provide every piece of the original cube
grid/header contract used by the current converter.

The validated golden10 build used 8 hn26 workers. It produced 196,753,047 bytes
from 230,675,294 bytes of compressed sources, a size ratio of 0.85294. Because
a full build would approach 1 TiB and duplicate the raw H/DM/restart payloads,
only the golden10 Stage-1 outputs are archived by default.

## Raw one-step separation

The remote source originally packed `output_DM0.npz` and binary charge restart
files together. `scripts/split_rhohd43k_one_step_dm_charge.py` streams each
source shard once and writes two independent physical datasets:

- `raw/abacus_original/one_step_dm/`;
- `raw/abacus_original/one_step_charge_restart/`.

It requires one-to-one material IDs, hashes every payload, and fully parses
every charge restart as float64/complex128 before committing an output shard.
The original combined package is retained outside the active raw namespace in
`raw/quarantine/` pending an explicit deletion decision.

Commands:

```bash
bash commands/rebuild_stage1_golden10_hn26.sh

# Deliberately guarded; writes a large temporary full dataset to hn26 /ssd.
CONFIRM_FULL=YES bash commands/rebuild_stage1_full_hn26.sh
```

## Stage 2: model-specific processing

Stage 2 is regenerated from raw/Stage 1 according to model needs:

- restart `rho(G)` -> real-space cube/CHGCAR for Charge3Net-HCD and ElectraFI;
- converged minus one-step restart -> DCD pickle for Charge3Net-DCD/EdenGNN;
- H/DM matrices -> symmetrized matrix trees -> HamGNN graphs;
- one-step matrices -> delta sidecars;
- H graph + sidecar + basis -> NextHAM prepared cache;
- symmetrized matrix tree -> DeepH-E3 input.

Full model-specific Stage-2 graph/cache trees are not archival data. Preserve
raw inputs, scripts, manifests, splits and the model-specific golden10 outputs
instead. The selected `multitask_ready_v1` intermediate is retained separately:
it contains only the HamGNN-readable symmetrized H/S/DM NPZ representation and
the full-precision restart-derived Charge3Net cubes. It intentionally excludes
duplicate HDF5 matrices, PyG graphs, ElectraFI CHGCAR, DCD and NextHAM caches.

The guarded copy and validation entry point is:

```bash
CONFIRM_FULL_READY=YES bash commands/backup_multitask_ready_full.sh all
```

## Validation order

1. Confirm source IDs and canonical charge archives.
2. Build Stage 1 with no overwrite.
3. Run `validate_rhohd43k_stage1.py`.
4. Rebuild the relevant Stage-2 golden10 format.
5. Compare file count, loader success, tensor shapes and numerical metrics with
   `processed/stage2/examples/`.
6. Only then launch a full model preprocessing job.
