# Third-party model code

This repository separates benchmark integration from upstream model code.

| Dependency | Upstream revision | Release form here | License |
|---|---|---|---|
| ChargE3Net | `AIforGreatGood/charge3net` | benchmark snapshots in `models/charge3net_*` | MIT |
| EdenGNN adaptation | ChargE3Net-derived local implementation | `models/edengnn` | MIT |
| HamGNN | `QuantumLab-ZY/HamGNN` | benchmark packages in `models/hamgnn*` | GPL-3.0 |
| ELECTRAFI | `5c422ddb5851663e6f60be4e6bef9a7916011faf` | upstream clone plus patch | PolyForm Noncommercial 1.0.0 |
| DeepH-E3 | `036bf95b996052ef778c5c38e3c54c2ac0e2b591` | benchmark snapshot in `models/deephe3_h_direct`; clone plus patch also provided | MIT |
| NextHAM | author-provided research snapshot | adapters only | no redistribution license found |
| ABACUS | `pincher-chen/abacus-develop@f467bd2980a71fd9414f45a1f1d65f14c3a33005` | external solver fork | LGPL-3.0 |
| ABACUSflow | `pincher-chen/ABACUSflow` | workflow driver (`abacus.py`) used by the label-generation and closed-loop job scripts | MIT |

Install the pinned public repositories and apply benchmark modifications:

```bash
bash third_party/fetch_public_models.sh
```

NextHAM source is not redistributed because the snapshot used in the study did
not contain a software license. `training/scripts/train_nextham_sidecar.py` and
the inference/export adapters are included, but users must obtain compatible
NextHAM source from its authors and place it at `third_party/NextHAM`.

The closed-loop runs used the `feature/out-hsr-npz` branch of the ABACUS fork:

```bash
git clone --branch feature/out-hsr-npz \
  https://github.com/pincher-chen/abacus-develop.git third_party/abacus-develop
git -C third_party/abacus-develop checkout f467bd2980a71fd9414f45a1f1d65f14c3a33005
```

Do not infer a single license for every subtree. Read each included license
before reuse, especially ELECTRAFI's noncommercial terms.
