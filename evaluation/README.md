# Closed-loop evaluation

`scripts/analyze_scf_table4.py` parses ABACUS logs and reports convergence,
paired iteration savings, accelerated/equal/slower fractions, achieved ratios,
and SCF-loop timing speedup.

```bash
python evaluation/scripts/analyze_scf_table4.py \
  /path/to/scf_init_benchmark_1999 \
  --reference-root /path/to/sad_reference \
  --output-dir evaluation/results/recomputed \
  --workers 32
```

Definitions for a strict converged pair `i` are:

- iteration saving: `Delta I_i = I_SAD,i - I_model,i` (positive is faster);
- achieved ratio: `I_model,i / I_SAD,i` (below one is faster);
- loop speedup: `t_SAD,i / t_model,i` (above one is faster).

Missing logs, runtime crashes, and runs reaching the configured SCF limit are
kept in the convergence denominator. Iteration and timing summaries use only
strict pairs. Timing sums the per-iteration `GE*` times from `running.log`; it
does not include neural inference, export, or the `INIT SCF` step that
precedes the first iteration. The camera-ready paper reports SCF speedup with
the `INIT SCF` step included and end-to-end speedup with inference included;
those analyses are in `aaai27/`.

The `slurm/reanalyze_table4_debug.sh` template uses a 30-minute debug job. Set
`BENCHMARK_ROOT`, `REFERENCE_ROOT`, and `OUTPUT_DIR` for the target system.

The released per-sample CSV already stores parsed iteration counts and loop
times, so its aggregate values can be reproduced without access to the remote
filesystem:

```bash
python evaluation/scripts/analyze_scf_table4.py . \
  --reference-root . \
  --details-csv evaluation/results/table4_details.csv \
  --output-dir /tmp/esb-table4 \
  --cases charge3net_dcd charge3net_tcd edengnn_dcd \
    electrafi_rho_direct hamgnn_dm_delta_updated hamgnn_dm_direct \
    hamgnn_h_direct deephe3_h_direct nextham_h_delta \
    oracle_density oracle_dm oracle_h
```

DeepH-E3 native block MAE can be regenerated before CSR export:

```bash
python evaluation/scripts/evaluate_deephe3_h5_accuracy.py \
  --ids-file inference/manifests/test1999.ids \
  --prediction-root /path/to/deephe3/predictions \
  --target-root /path/to/deephe3/processed/test \
  --out-dir /tmp/deephe3-native-error \
  --workers 16
```
