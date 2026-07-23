# Inference and ABACUS export

The frozen inference set is `manifests/test1999.ids`. Raw neural outputs are
not accepted as benchmark inputs: every prediction is converted into the
complete state consumed by ABACUS.

## Output contract

| Target | Per-material output | ABACUS interface |
|---|---|---|
| charge density | double-precision charge restart | `init_chg file` |
| density matrix | `dmrs1_nao.csr` | `init_chg dm` |
| Hamiltonian | `hrs1_nao.csr` | `init_chg hr` |

Core entry points:

- `scripts/postprocess/convert_charge3net_npy_to_abacus_restart.py`
- `scripts/postprocess/reconstruct_edengnn_dcd_to_abacus_restart.py`
- `scripts/export/export_hamgnn_h_csr.py`
- `scripts/export/export_nextham_delta_h_csr.py`
- `scripts/deephe3_stream_infer.py` and `scripts/export_deephe3_h_csr.py`
  for DeepH-E3

All Python entry points expose `--help`. Frozen weights are under
`../checkpoints/`. Shell files under `scripts/` are NSCC launch records; set
the project, checkpoint, data, split, output, Python, and GPU variables for
the target machine.

For DeepH-E3, use the released source snapshot, architecture metadata, and
checkpoint directly:

```bash
python inference/scripts/deephe3_stream_infer.py \
  --model-dir models/deephe3_h_direct/frozen_model \
  --checkpoint checkpoints/deephe3_h_direct.pkl \
  --processed-root /path/to/deephe3/processed/test \
  --ids-file inference/manifests/test1999.ids \
  --out-dir outputs/deephe3_h5 \
  --progress-csv outputs/deephe3_h5/progress.csv \
  --device cuda:0

python inference/scripts/export_deephe3_h_csr.py \
  --ids-file inference/manifests/test1999.ids \
  --prediction-root outputs/deephe3_h5 \
  --processed-root /path/to/deephe3/processed/test \
  --out-dir outputs/deephe3_abacus \
  --progress-csv outputs/deephe3_abacus/progress.csv
```

For residual models, the exporter reconstructs `rho0 + delta-rho`,
`D0 + delta-D`, or `H0 + delta-H`. Never evaluate or inject an uncombined
residual as if it were a complete electronic state.

See `MODEL_PROVENANCE.md` for checkpoint identities and
`../evaluation/README.md` for the paired closed-loop analysis.
