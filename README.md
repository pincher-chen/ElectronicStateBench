# ElectronicStateBench

ElectronicStateBench is the reproduction repository for a periodic-DFT
benchmark of learned SCF initializers. It evaluates three representations of
the same electronic state in one ABACUS workflow:

- real-space charge density (`rho`);
- localized-orbital density matrix (`D`);
- localized-orbital Hamiltonian (`H`).

The central question is closed-loop: does injecting a predicted state reduce
the number or time of self-consistent-field (SCF) iterations relative to the
standard superposition-of-atomic-densities (SAD) initializer?

## What is included

| Path | Contents |
|---|---|
| `data/` | rhoHD-43K contract, fixed split, 1,999-test manifest, and three aligned examples |
| `dataset/` | deterministic preprocessing and validation code |
| `training/` | final configurations, launch recipes, and custom training adapters |
| `inference/` | model inference, residual reconstruction, and ABACUS export code |
| `checkpoints/` | eight frozen inference checkpoints stored with Git LFS |
| `evaluation/` | paired SCF-log analysis, native-error metrics, paper-figure code, and released results |
| `models/` | redistributable model snapshots used by the benchmark |
| `patches/` | pinned patches for ELECTRAFI and the optional DeepH-E3 extension |
| `third_party/` | dependency revisions, licenses, and installation helper |

The paper comparison contains eight learned initializers: ELECTRAFI-rho,
Charge3Net-E3-rho, Charge3Net-E3-delta-rho, EdenGNN-delta-rho,
HamGNN-Matrix-D, HamGNN-Matrix-delta-D, HamGNN-Matrix-H, and
NextHAM-delta-H. DeepH-E3-H is retained as an optional extension and is not
part of the reported eight-model table.

## Quick verification

The examples are deliberately small enough for GitHub. Each archive contains
one structure, converged `H`, overlap `S`, density matrix `D`, binary ABACUS
charge restart, grid metadata, and checksums.

```bash
git lfs install
git clone --recursive https://github.com/pincher-chen/ElectronicStateBench.git
cd ElectronicStateBench
make check
```

Inspect one example without extracting it:

```bash
tar -tzf data/examples/agm003157768.tar.gz
```

## Reproduction levels

1. **Data smoke test:** validate the three bundled examples with
   `dataset/commands/verify_golden_examples.sh`.
2. **Model training/inference:** materialize model-specific inputs from the
   complete rhoHD-43K corpus, install the pinned third-party code, and use the
   recipes under `training/` and `inference/`.
3. **Closed-loop evaluation:** export an ABACUS-readable charge restart,
   `dmrs1_nao.csr`, or `hrs1_nao.csr`; run the same ABACUS build and numerical
   settings for learned and SAD initializers; analyze paired logs with
   `evaluation/scripts/analyze_scf_table4.py`.
4. **Paper artifacts:** regenerate summary tables and figures from
   `evaluation/results/` and `evaluation/figures/`.

Full rhoHD-43K is not committed because its canonical and model-specific
representations are several terabytes. The fixed 43,851-material split and
1,999-material closed-loop subset are committed. See [data/README.md](data/README.md)
for the release boundary and archive schema.

## Reproducibility notes

- The dataset has 43,851 aligned non-magnetic (`nspin=1`) crystals selected
  from Alexandria and recomputed with one ABACUS LCAO protocol.
- Residual predictions are always reconstructed into a complete state before
  native-error or SCF evaluation.
- SCF statistics use strict pairs for which both the learned and SAD runs
  converge. Failed or missing runs remain in the convergence denominator.
- Reported SCF-loop timing excludes neural inference, serialization, and
  residual-reference generation.
- The eight frozen inference checkpoints are stored with Git LFS under
  `checkpoints/`. `inference/MODEL_PROVENANCE.md` records their identities and
  SHA-256 digests.

## Software and licenses

The benchmark orchestration code is released under GPL-3.0 because the
redistributed HamGNN-derived components are GPL-3.0. Individual model folders
retain their upstream license files. ELECTRAFI is PolyForm Noncommercial
1.0.0. The example structures originate from the CC BY 4.0 Alexandria
database; derived ABACUS labels and examples are released under CC BY 4.0.
See `THIRD_PARTY.md` before reuse.

## Citation

The paper citation will be added after publication. Until then, cite this
repository by commit hash and cite Alexandria, ABACUS, and every evaluated
model used in an experiment.
