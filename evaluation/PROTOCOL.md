# ABACUS protocol

All labels and closed-loop calculations use a spin-unpolarized periodic LCAO
workflow with:

- ABACUS 3.11.0-beta.4-based fork at commit
  `f467bd2980a71fd9414f45a1f1d65f14c3a33005`;
- PBE exchange-correlation functional;
- SG15 optimized norm-conserving pseudopotentials;
- double-zeta-plus-polarization numerical atomic orbitals;
- the same material-specific pseudopotentials, orbital files, k-point mesh,
  MPI resources, and OpenMP layout for every paired run;
- `scf_thr = 1e-7`, `scf_nmax = 100`, Broyden mixing with
  `mixing_beta = 0.2`, and one OpenMP thread per MPI rank.

Only the initialization mode and its state file differ between a model run and
its paired SAD baseline:

```text
init_chg auto  # SAD baseline
init_chg file  # charge restart
init_chg dm    # dmrs1_nao.csr
init_chg hr    # hrs1_nao.csr
```

The scripts in `slurm/remote_abacus_*.sh` are the exact job-family recipes
with storage roots replaced by `/path/to/...`. Validate one material and one
MPI layout before submitting the complete frozen set.
