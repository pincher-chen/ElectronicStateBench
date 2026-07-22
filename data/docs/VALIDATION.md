# Validation record

Date: 2026-07-21  
Node: hn26  
Workers: 8  
Samples: the common golden10 set

## Stage-1 archive validation

- Build status: 10/10 successful.
- Validation status: 10/10 successful.
- Cube density bodies present in Stage-1 archives: 0.
- Stored FFT-grid shapes matched the original cube shapes: 10/10.
- Restart reconstructions contained only finite values: 10/10.
- Source compressed bytes: 230,675,294.
- Stage-1 compressed bytes: 196,753,047.
- Stage-1/source ratio: 0.85294.

The restart-vs-printed-cube difference is expected because the printed cube is
limited to about four significant digits:

| Metric | Median | Minimum | Maximum |
|---|---:|---:|---:|
| Relative L2 | 1.46505e-4 | 1.05323e-4 | 1.83442e-4 |
| Raw-grid MAE | 6.36852e-6 | 3.23041e-6 | 1.22879e-5 |

The per-sample record is stored at
`processed/stage1/golden10/validation.csv`. These results show that the cube
header is sufficient for grid reconstruction and that retaining its low-
precision density body is unnecessary in processed data.

## Representative Stage-2 loader checks

The physical model-local golden examples were reopened after copying:

- ElectraFI restart-derived `CHGCAR.lz4`: decompression/header check passed.
- DCD pickle: deserialization passed; stored object type is `tuple`.
- HamGNN H and DM graphs: `torch.load` returned PyG `Data` objects.
- HamGNN-DM-delta sidecar: `torch.load` returned a dictionary.
- NextHAM prepared cache: `torch.load` returned a dictionary.
- DeepH H matrix HDF5: opened successfully with 678 top-level keys for the
  representative sample.
- DM matrix HDF5: opened successfully with 678 top-level keys for the same
  representative sample.

## Physical migration validation

- Former dataset-root `HCD`, `HCD_DM`, `HCD_C`, one-step DM/charge, recovery,
  and `HCD_processed` entries were moved into this package; all six old entries
  are absent.
- The converged H/S, DM, and charge-restart directories each retain 43,913
  archives.
- The cross-filesystem one-step H copy contains 351 files and
  297,204,699,278 file bytes, exactly matching its retained SSD source. An
  `rsync -ani` dry run reported zero changes.
- The package tree contains zero symbolic links. The copied one-step H source
  also contains no symbolic links or partial files.
- Charge3Net-DCD and EdenGNN-DCD each contain 10 independent physical files;
  corresponding files are byte-identical. DeepH-E3 likewise uses a physical
  110-file matrix tree.
- Golden-example inventory validation passed for all 10 aligned samples, and
  all recovery-bundle entries passed `SHA256SUMS` verification.

## One-step DM/charge physical separation

Date: 2026-07-22  
Node: hn26  
Workers: 12

- Original combined shards: 86 archives, 43,818 paired samples, and
  657,988,551,799 compressed bytes.
- Recovered additions: 2 paired samples (`agm002133203`, `agm026709545`).
- Canonical result: 43,820 unique IDs in each dataset, 31 requested IDs still
  missing, and 87 physical shards per dataset.
- DM/charge ID sets are exactly equal; neither manifest contains duplicates.
- Charge manifest precision is uniformly little-endian float64 (`<f8`) for the
  reciprocal lattice and complex128 (`<c16`) for `rho(G)`; all files have
  `nspin=1`.
- Full reverse validation reopened 174/174 output archives and 87,640/87,640
  payloads. It checked gzip/tar integrity, names, counts, payload sizes,
  SHA-256 against the combined source, finite values, record markers, exact
  record length, and charge restart precision. All checks passed.
- Active split archive bytes: 674,043,306,228. Payload bytes read during final
  validation: 948,755,426,932.

The machine-readable record is
`docs/one_step_split_validation.json`. The superseded combined source remains
under `raw/quarantine/` and is excluded from active manifests.
