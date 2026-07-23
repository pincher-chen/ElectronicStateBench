# Frozen model provenance

The following frozen checkpoints are distributed through Git LFS under
`checkpoints/`. Verify every file before inference with
`sha256sum -c checkpoints/SHA256SUMS`.

| Target | Model/objective | File | Checkpoint SHA-256 |
|---|---|---|---|
| rho | ELECTRAFI direct | `electrafi_rho_direct.ckpt` | `bf12b1affb13a508e6b5c15f9502716c34a77d3af54a6681ee8d37b1f46c670a` |
| rho | Charge3Net-E3 direct | `charge3net_e3_rho_direct.pt` | `4a08828f2abdd2bbeac7169ee9843a1af206c98cea31d82771af1899da6a948c` |
| rho | Charge3Net-E3 residual | `charge3net_e3_rho_residual.pt` | `428aa994dd136d7efbf7e7d5f3606a2b5f85e3f2693f9a41704f2e6c5627d0bd` |
| rho | EdenGNN residual | `edengnn_rho_residual.pt` | `1bafe37851450a9312f8a9aceffb15c0364b2b3864a18eaa99b7b463cc30a7c9` |
| D | HamGNN-Matrix direct | `hamgnn_matrix_d_direct.ckpt` | `7d98a348a13e6ce9394ce489dab2ad9df74ca00dbfd7727459bf7f3054be99e5` |
| D | HamGNN-Matrix residual | `hamgnn_matrix_d_residual.ckpt` | `f3694141bfbd8b3ed711cda3ca97845589b255a9c609e72c87792a7475be2855` |
| H | HamGNN-Matrix direct | `hamgnn_matrix_h_direct.ckpt` | `e955bc47e11a4291d7a57960f5f36e41fe330d81f0e5d75723f40cc44cee3bbd` |
| H | DeepH-E3 direct, epoch 27 | `deephe3_h_direct.pkl` | `cb2fc10c70a1afb05ef1cdb903e297214c77844c2c503f5ead03bcd59bc739dc` |
| H | NextHAM residual | `nextham_h_residual.pt` | `70ac85d206fd47f6cc2357f34e48e5d89f194d83cd8f76ca31fedccd4e5791fa` |

DeepH-E3 model-construction metadata and the exact training-source snapshot are
under `../models/deephe3_h_direct/frozen_model/src/`. The selected checkpoint
has validation loss `2.1112794410174814e-4`; additional selection metadata are
in `models/deephe3_h_direct_selected_20260722.json`.

The inference contract is one directory per material:

- charge density: double-precision ABACUS charge restart;
- density matrix: `dmrs1_nao.csr`;
- Hamiltonian: `hrs1_nao.csr`.

Residual outputs must be added to their matching solver-native one-step state
before native accuracy or SCF evaluation.
