# Dataset preparation

`scripts/` is the exact model-independent preprocessing snapshot used to build
rhoHD-43K. It never needs to rewrite native ABACUS calculations.

Main stages:

```bash
# Build deterministic H/S/D/rho archives.
python dataset/scripts/prepare_rhohd43k_stage1.py --help

# Validate archive members, shapes, and checksums.
python dataset/scripts/validate_rhohd43k_stage1.py --help

# Create matrix and graph representations.
python dataset/scripts/prepare_matrix_dataset.py --help
python dataset/scripts/prepare_hamgnn_graph_cache.py --help

# Split one-step DM and charge data used by residual tasks.
python dataset/scripts/split_rhohd43k_one_step_dm_charge.py --help
```

The `commands/` files are NSCC reference recipes. Set their root variables for
the local storage layout before use. Full rebuild commands are guarded because
they can write terabytes of derived data.
