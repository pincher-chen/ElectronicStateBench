# DeepH-E3 direct Hamiltonian baseline

This directory is the source snapshot used to train and infer the
DeepH-E3-\(H\) baseline in ElectronicStateBench. It starts from upstream
DeepH-E3 commit `036bf95b996052ef778c5c38e3c54c2ac0e2b591` and is distributed
under the upstream MIT license in `LICENSE`.

The benchmark adaptation adds:

- heterogeneous multi-element ABACUS datasets with a validated orbital basis;
- fixed train/validation/test lists and lazy per-structure loading;
- multi-GPU distributed data-parallel training;
- a scalable ordered-endpoint element encoder;
- bounded-memory streaming inference and ABACUS Hamiltonian CSR export.

The same changes can be audited independently as
`../../patches/deephe3-rhohd43k.patch`. The original project documentation is
preserved in `UPSTREAM_README.md`.

## Frozen model

`frozen_model/src/` contains the exact architecture builder, element/orbital
vocabulary, output-block specification, training configuration, and saved
DeepH-E3 source snapshot associated with the released checkpoint. The
checkpoint itself is stored by Git LFS at
`../../checkpoints/deephe3_h_direct.pkl`.

| Property | Value |
|---|---:|
| Objective | direct converged Hamiltonian |
| Selected epoch | 27 |
| Validation loss | `2.1112794410174814e-4` |
| Trainable parameters | 4,543,773 |
| Checkpoint bytes | 57,383,419 |
| Checkpoint SHA-256 | `cb2fc10c70a1afb05ef1cdb903e297214c77844c2c503f5ead03bcd59bc739dc` |

The checkpoint contains PyTorch pickle data. Verify its checksum and load it
only from a trusted checkout.

## Reproduction entry points

- Training configuration:
  `../../training/configs/deephe3_h_fixed_4gpu.ini`
- Streaming inference: `../../inference/scripts/deephe3_stream_infer.py`
- ABACUS CSR export: `../../inference/scripts/export_deephe3_h_csr.py`
- Two-GPU NSCC launch record:
  `../../inference/scripts/run_deephe3_h_infer_hn29.sh`
- Fixed evaluation IDs: `../../inference/manifests/test1999.ids`

The full preprocessed rhoHD-43K corpus is external because it is several
terabytes. See `../../data/README.md` for the data contract and bundled
examples.
