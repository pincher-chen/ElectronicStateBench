# ElectronicStateBench

> **Accepted at AAAI-27.** This repository accompanies the paper
> *Do Learned Electronic States Accelerate DFT? A Closed-Loop Study of SCF
> Initialization* by Pin Chen, Jiang Li, and Yutong Lu (AAAI 2027).
> Analyses added for the camera-ready version are in
> [`evaluation/aaai27/`](evaluation/aaai27/README.md).

<p align="center">
  <img src="docs/figure1.png" alt="One ground state, three views: the charge density rho, Hamiltonian H and density matrix D are linked by the SCF loop (build H from rho, diagonalize to D, reconstruct rho), and a learned initial state can enter at any of the three." width="55%">
</p>

ElectronicStateBench is the reproduction repository for a periodic-DFT
benchmark of learned SCF initializers. It evaluates three representations of
the same electronic state in one ABACUS workflow:

- real-space charge density (`rho`);
- localized-orbital density matrix (`D`);
- localized-orbital Hamiltonian (`H`).

The central question is closed-loop: does injecting a predicted state reduce
the number or time of self-consistent-field (SCF) iterations relative to the
standard superposition-of-atomic-densities (SAD) initializer?

<p align="center">
  <img src="docs/coverage.png" alt="Coverage of rhoHD-43K and its 1,999-crystal closed-loop test set: atoms per cell, elements per crystal, and element abundance on the periodic table." width="100%">
</p>

<p align="center">
  <img src="docs/closed_loop.png" alt="Closed-loop results: (a) oracle and best learned median iteration reduction for rho, D and H; (b) native error relative to the SAD-derived reference versus median paired iteration reduction for all nine learned initializers." width="100%">
</p>

Exact converged states cut the median SCF count from 16 iterations to one for
all three representations, but only the learned densities accelerate the loop
(left). Native error alone does not predict the outcome: NextHAM-delta-H beats
its `H0` reference offline yet slows the median loop (right). These are Figures
3 and 4 of the paper.

## What is included

| Path | Contents |
|---|---|
| `data/` | rhoHD-43K contract, fixed split, 1,999-test manifest, and three aligned examples |
| `dataset/` | deterministic preprocessing and validation code |
| `training/` | final configurations, launch recipes, and custom training adapters |
| `inference/` | model inference, residual reconstruction, and ABACUS export code |
| `checkpoints/` | nine frozen inference checkpoints and two camera-ready residual-density retrains, stored with Git LFS |
| `evaluation/` | paired SCF-log analysis, native-error metrics, paper-figure code, released results, and the camera-ready analyses in `evaluation/aaai27/` |
| `models/` | redistributable model snapshots used by the benchmark |
| `patches/` | pinned patches for ELECTRAFI and DeepH-E3 |
| `third_party/` | dependency revisions, licenses, and installation helper |

The paper comparison contains nine learned initializers: ELECTRAFI-rho,
Charge3Net-E3-rho, Charge3Net-E3-delta-rho, EdenGNN-delta-rho,
HamGNN-Matrix-D, HamGNN-Matrix-delta-D, HamGNN-Matrix-H, DeepH-E3-H, and
NextHAM-delta-H.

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
3. **Closed-loop evaluation:** export an ABACUS-readable charge restart or real-space cube,
   `dmrs1_nao.csr`, or `hrs1_nao.csr`; run the same ABACUS build and numerical
   settings for learned and SAD initializers; analyze paired logs with
   `evaluation/scripts/analyze_scf_table4.py`.
4. **Paper artifacts:** regenerate summary tables and figures from
   `evaluation/results/` and `evaluation/figures/` (`make_fig1.py` for Figure 1,
   `make_fig_hcd_coverage.py` for Figure 3, `make_paper_figures.py` for Figure 4). The camera-ready timing
   (including initialization and inference), final-state agreement,
   constraint/spectral diagnostics, and interpolated-oracle results are
   regenerated from `evaluation/aaai27/`; see its README.

Full rhoHD-43K is not committed because its canonical and model-specific
representations are several terabytes; it is distributed through the AI4M
platform, <https://ai4m.nscc-gz.cn/>. The fixed 43,851-material split and
1,999-material closed-loop subset are committed. See [data/README.md](data/README.md)
for the release boundary and archive schema.

## Reproducibility notes

- The dataset has 43,851 aligned non-magnetic (`nspin=1`) crystals selected
  from Alexandria and recomputed with one ABACUS LCAO protocol.
- Residual predictions are always reconstructed into a complete state before
  native-error or SCF evaluation.
- SCF statistics use strict pairs for which both the learned and SAD runs
  converge. Failed or missing runs remain in the convergence denominator.
- `evaluation/results/` reports SCF-loop time: the sum of per-iteration
  times, excluding neural inference, serialization, residual-reference
  generation, and the interface initialization step (initial eigensolve for
  injected `H`, charge reconstruction for injected `D`). The camera-ready
  Table 3 adds the initialization step and an end-to-end column that also counts
  recorded inference and residual-reference generation (1.06-1.18x for the
  learned densities); both are in `evaluation/aaai27/`.
- The nine frozen inference checkpoints, and the two residual-density
  checkpoints retrained for the camera-ready version, are stored with Git LFS under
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

If you use this benchmark, please cite the paper (volume and pages will be
added once the AAAI-27 proceedings are published):

```bibtex
@inproceedings{chen2027learned,
  title     = {Do Learned Electronic States Accelerate {DFT}? A Closed-Loop Study of {SCF} Initialization},
  author    = {Chen, Pin and Li, Jiang and Lu, Yutong},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

Please also cite this repository by commit hash, and cite Alexandria, ABACUS,
and every evaluated model used in an experiment.
