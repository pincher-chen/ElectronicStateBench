# HamGNN-DM-delta

This is a full vendored copy of the HamGNN source tree for first-step density
matrix residual learning. It does not import the local `hamgnn2` or
`hamgnn_dm` packages.

For each material, the graph cache supplies the converged density matrix
`D*`; the `d1_sidecar_fixed_v2` sidecar supplies the symmetry-completed one-step
ABACUS density matrix `D1` as `Hon0` and `Hoff0`. With
`output_nets.HamGNN_out.add_H0: true`, the model output is
`D1 + ΔD_theta` and the loss against `D*` is a residual objective.

The sidecar is joined dynamically by this package's own PT dataset loader, so
the 6.7-TB graph cache is not copied a second time. The standalone tools under
`tools/` parse and symmetrize raw `output_DM0.npz` from staged shard tarballs,
then reject a sample when any graph-required fixed R block is absent.

Run the full hn26 staging workflow with:

```bash
yhbatch jobs/stage_hamgnn_dm_delta_hn26.sh
```
