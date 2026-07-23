# Training

Final hyperparameters are under `configs/`; the shell files under `slurm/`
record the GPU and DDP recipes used on NSCC nodes. Site paths are represented
as `/path/to/...` and must be supplied through the documented environment
variables or changed for another cluster.

| Target | Model | Entry point |
|---|---|---|
| rho | ELECTRAFI direct | `slurm/electrafi_hcd_restart_4gpu_hn26.sh` |
| rho | Charge3Net-E3 direct | `slurm/charge3net_hcd_restart_4gpu_hn26_train.sh` |
| delta-rho | Charge3Net-E3 residual | `slurm/charge3net_hcd_restart_dcd_4gpu_hn26_train.sh` |
| delta-rho | EdenGNN residual | `slurm/train_edengnn_paper_solver_hcd_restart_4gpu_hn26.sh` |
| H | HamGNN-Matrix direct | `slurm/hamgnn2_hcd_h_medium_4gpu_fixed.sh` |
| H | DeepH-E3 direct | `configs/deephe3_h_fixed_4gpu.ini` |
| D | HamGNN-Matrix direct | `slurm/_run_hamgnn_dm_full_2gpu_fixed.sh` |
| delta-D | HamGNN-Matrix residual | `slurm/run_hamgnn_dm_delta_full_2gpu_hn29.sh` |
| delta-H | NextHAM residual | `slurm/run_nextham_h_delta_prepared_4gpu_209320.sh` |

Launch the DeepH-E3 four-GPU run from the repository root after replacing the
data and output paths in its configuration:

```bash
torchrun --standalone --nproc-per-node=4 \
  models/deephe3_h_direct/deephe3-train.py \
  training/configs/deephe3_h_fixed_4gpu.ini
```

Before a full run, install model dependencies as described in
`third_party/README.md`, materialize the model-specific Stage-2 data, and run a
one-example forward/export smoke test. Checkpoint hashes are recorded in
`inference/MODEL_PROVENANCE.md`.
