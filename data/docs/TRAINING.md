# Preprocessing and training commands

The scripts/configs used by the current project are copied under
`scripts/snapshot/`. Shared-storage defaults have been updated to the physical
`rhoHD-43K` paths; node-local `/ssd` staging paths remain unchanged. Run the
corresponding source script from the elecnet repository.

## Density models

```bash
# Build restart-derived converged density representations on hn26
bash jobs/prepare_hcd_restart_density_hn26.sh

# ElectraFI with restart-derived CHGCAR
bash jobs/electrafi_hcd_restart_4gpu_hn26.sh

# Charge3Net with converged restart-derived density
bash jobs/charge3net_hcd_restart_4gpu_hn26_train.sh

# Charge3Net difference-charge-density model
bash jobs/charge3net_hcd_restart_dcd_4gpu_hn26_train.sh

# EdenGNN paper DCD solver
bash jobs/train_edengnn_paper_solver_hcd_restart_4gpu_hn26.sh
```

## Hamiltonian and density-matrix models

```bash
# Rebuild and validate canonical DM-only / charge-restart-only shards on hn26
WORKERS=12 bash commands/split_one_step_dm_charge_hn26.sh

# Fixed H matrices and HamGNN-H graphs
WORKERS=64 bash jobs/prepare_hcd_h_fixed_hn29.sh

# Fixed DM matrices and HamGNN-DM graphs
WORKERS=64 bash jobs/prepare_hcd_dm_fixed_hn29.sh

# HamGNN-H
bash jobs/hamgnn2_hcd_h_medium_4gpu_fixed.sh

# HamGNN-DM
bash jobs/_run_hamgnn_dm_full_2gpu_fixed.sh

# Stage and train HamGNN-DM-delta
WORKERS=4 bash jobs/stage_hamgnn_dm_delta_hn29.sh
bash jobs/run_hamgnn_dm_delta_full_2gpu_hn29.sh

# NextHAM-H-delta
bash jobs/run_nextham_h_delta_prepared_4gpu_209320.sh

# DeepH-E3-H-fixed
cd third_party/DeepH-E3
python deephe3-train.py hn29_full_train_4gpu.ini
```

Before a new full run, compare its preprocessing output against the matching
golden10 directory and record the software environment and source revision.
