# Frozen inference checkpoints

This directory contains the eight checkpoints used by the released benchmark.
The 545.2 MiB payload is stored with Git LFS; install Git LFS before cloning or
run `git lfs pull` in an existing clone.

| File | Target | Objective | Size (bytes) |
|---|---|---|---:|
| `electrafi_rho_direct.ckpt` | rho | direct | 361,966,398 |
| `charge3net_e3_rho_direct.pt` | rho | direct | 23,630,837 |
| `charge3net_e3_rho_residual.pt` | rho | residual | 23,630,837 |
| `edengnn_rho_residual.pt` | rho | residual | 11,073,438 |
| `hamgnn_matrix_d_direct.ckpt` | D | direct | 43,124,114 |
| `hamgnn_matrix_d_residual.ckpt` | D | residual | 43,124,050 |
| `hamgnn_matrix_h_direct.ckpt` | H | direct | 43,124,050 |
| `nextham_h_residual.pt` | H | residual | 21,972,008 |

Verify all binaries from the repository root:

```bash
sha256sum -c checkpoints/SHA256SUMS
```

PyTorch checkpoints use pickle-based serialization. Load only files obtained
from this repository and verified against the committed SHA-256 manifest.
