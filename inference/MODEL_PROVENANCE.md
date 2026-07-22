# Frozen model provenance

The following checkpoints produced the released paper outputs. Checkpoint
binaries are excluded from Git; verify every locally restored file before
inference.

| Target | Model/objective | Checkpoint SHA-256 |
|---|---|---|
| rho | ELECTRAFI direct | `bf12b1affb13a508e6b5c15f9502716c34a77d3af54a6681ee8d37b1f46c670a` |
| rho | Charge3Net-E3 direct | `4a08828f2abdd2bbeac7169ee9843a1af206c98cea31d82771af1899da6a948c` |
| rho | Charge3Net-E3 residual | `fc03b2d931dab8d4bd547c1d265cc6368b6fabc0374bffda0598f029b867119a` |
| rho | EdenGNN residual | `1bafe37851450a9312f8a9aceffb15c0364b2b3864a18eaa99b7b463cc30a7c9` |
| D | HamGNN-Matrix direct | `7d98a348a13e6ce9394ce489dab2ad9df74ca00dbfd7727459bf7f3054be99e5` |
| D | HamGNN-Matrix residual | `6aea12c2079cd9f2b5666aae54489d1fe4760000e966c56c18beaf02ec0bb441` |
| H | HamGNN-Matrix direct | `e955bc47e11a4291d7a57960f5f36e41fe330d81f0e5d75723f40cc44cee3bbd` |
| H | NextHAM residual | `70ac85d206fd47f6cc2357f34e48e5d89f194d83cd8f76ca31fedccd4e5791fa` |

Optional DeepH-E3 extension checkpoint metadata are in
`models/deephe3_h_direct_selected_20260722.json`. Its result is intentionally
not mixed into the released eight-model benchmark.

The inference contract is one directory per material:

- charge density: double-precision ABACUS charge restart;
- density matrix: `dmrs1_nao.csr`;
- Hamiltonian: `hrs1_nao.csr`.

Residual outputs must be added to their matching solver-native one-step state
before native accuracy or SCF evaluation.
