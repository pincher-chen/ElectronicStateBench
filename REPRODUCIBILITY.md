# Reproducibility checklist

## Released inputs

- rhoHD-43K split: 39,851 / 2,000 / 2,000.
- Closed-loop set: 1,999 frozen test IDs.
- Three checksum-verified H/S/D/rho examples.
- Final training configurations and checkpoint SHA-256 values.
- Model-specific preprocessing, inference, reconstruction, and export code.
- ABACUS job-family scripts and pinned solver revision.
- Per-sample and aggregate SCF results with an executable analyzer.

## Required external artifacts

- Full native rhoHD-43K archives or a future archival release.
- SG15 pseudopotential and DZP orbital files used by the ABACUS runs.
- Frozen model checkpoints matching `inference/MODEL_PROVENANCE.md`.
- ELECTRAFI and DeepH-E3 checkouts installed by
  `third_party/fetch_public_models.sh`.
- A compatible NextHAM source snapshot obtained from its authors.

## Run record

For every full reproduction, retain:

1. Git commit and dirty status for this repository and every dependency.
2. SHA-256 hashes for data shards, checkpoints, and exported initial states.
3. Python package lock/export, CUDA and driver versions, GPU type, and node.
4. ABACUS commit, build options, linked MPI/HDF5 libraries, and executable hash.
5. Scheduler script, job ID, exit state, stdout/stderr, and all SCF logs.
6. The exact analyzer command and unmodified per-sample CSV used for tables.

Do not compare averages over different convergence populations. Convergence is
reported over all attempted structures; iteration and timing differences are
computed over strict converged pairs only.
