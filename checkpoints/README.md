# Frozen inference checkpoints

This directory contains the nine checkpoints used by the released benchmark and
the two residual-density checkpoints retrained for the AAAI-27 camera-ready version.
The 633.0 MiB payload is stored with Git LFS; install Git LFS before cloning or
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
| `deephe3_h_direct.pkl` | H | direct | 57,383,419 |
| `nextham_h_residual.pt` | H | residual | 21,972,008 |
| `charge3net_e3_rho_residual_camera_ready.pt` | rho | residual (camera-ready, vs rho_SAD) | 23,629,882 |
| `edengnn_rho_residual_camera_ready.pt` | rho | residual (camera-ready, vs rho_SAD, periodic graphs) | 11,073,438 |

Verify all binaries from the repository root:

```bash
sha256sum -c checkpoints/SHA256SUMS
```

PyTorch checkpoints use pickle-based serialization. Load only files obtained
from this repository and verified against the committed SHA-256 manifest.
