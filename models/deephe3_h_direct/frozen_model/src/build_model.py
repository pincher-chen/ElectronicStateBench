from deephe3_1 import Net
net = Net(
    num_species=67,
    irreps_embed_node='64x0e',
    irreps_edge_init='64x0e',
    irreps_sh='1x0e+1x1o+1x2e+1x3o+1x4e',
    irreps_mid_node='64x0e+64x0o+32x1o+16x1e+8x2o+16x2e+8x3o+8x3e',
    irreps_post_node='64x0e+64x0o+32x1o+16x1e+8x2o+16x2e+8x3o+8x3e',
    irreps_out_node='1x0e',
    irreps_mid_edge='64x0e+64x0o+32x1o+16x1e+8x2o+16x2e+8x3o+8x3e',
    irreps_post_edge='40x0e+56x1o+24x1e+24x2o+56x2e+40x3o+24x3e+8x4o+24x4e+8x5o+4x5e+4x6e',
    irreps_out_edge='1x0e+1x0e+1x1o+1x0e+1x0e+1x1o+1x1o+1x1o+1x0e+1x1e+1x2e+1x0e+1x0e+1x0e+1x0e+1x1o+1x1o+1x1o+1x2e+1x1o+1x2e+1x0e+1x1e+1x2e+1x1o+1x2o+1x3o+1x1o+1x1o+1x1o+1x1o+1x0e+1x1e+1x2e+1x0e+1x1e+1x2e+1x2e+1x3o+1x2e+1x3o+1x1o+1x2o+1x3o+1x2e+1x3e+1x4e+1x3o+1x3o+1x2e+1x3e+1x4e+1x0e+1x0e+1x1o+1x0e+1x0e+1x1o+1x0e+1x0e+1x0e+1x0e+1x1o+1x2e+1x1o+1x2e+1x1o+1x1o+1x1o+1x1o+1x2e+1x3o+1x2e+1x3o+1x3o+1x3o+1x1o+1x1o+1x0e+1x1e+1x2e+1x2e+1x2e+1x1o+1x2o+1x3o+1x1o+1x1o+1x2e+1x2e+1x0e+1x1e+1x2e+1x1o+1x2o+1x3o+1x1o+1x2o+1x3o+1x0e+1x1e+1x2e+1x3e+1x4e+1x0e+1x1e+1x2e+1x0e+1x1e+1x2e+1x1o+1x2o+1x3o+1x1o+1x2o+1x3o+1x1o+1x2o+1x3o+1x2e+1x3e+1x4e+1x0e+1x1e+1x2e+1x3e+1x4e+1x1o+1x2o+1x3o+1x4o+1x5o+1x2e+1x3e+1x4e+1x1o+1x2o+1x3o+1x4o+1x5o+1x1o+1x1o+1x0e+1x1e+1x2e+1x1o+1x1o+1x0e+1x1e+1x2e+1x1o+1x1o+1x1o+1x1o+1x0e+1x1e+1x2e+1x1o+1x2o+1x3o+1x0e+1x1e+1x2e+1x1o+1x2o+1x3o+1x0e+1x1e+1x2e+1x0e+1x1e+1x2e+1x0e+1x1e+1x2e+1x0e+1x1e+1x2e+1x1o+1x2o+1x3o+1x2e+1x3e+1x4e+1x1o+1x2o+1x3o+1x2e+1x3e+1x4e+1x2e+1x3e+1x4e+1x2e+1x3e+1x4e+1x2e+1x2e+1x1o+1x2o+1x3o+1x3o+1x3o+1x2e+1x3e+1x4e+1x2e+1x2e+1x3o+1x3o+1x1o+1x2o+1x3o+1x0e+1x1e+1x2e+1x3e+1x4e+1x2e+1x3e+1x4e+1x1o+1x2o+1x3o+1x4o+1x5o+1x1o+1x2o+1x3o+1x1o+1x2o+1x3o+1x2e+1x3e+1x4e+1x2e+1x3e+1x4e+1x0e+1x1e+1x2e+1x3e+1x4e+1x1o+1x2o+1x3o+1x4o+1x5o+1x1o+1x2o+1x3o+1x4o+1x5o+1x0e+1x1e+1x2e+1x3e+1x4e+1x5e+1x6e+1x1o+1x2o+1x3o+1x4o+1x5o+1x0e+1x1e+1x2e+1x3e+1x4e+1x5e+1x6e+1x3o+1x3o+1x2e+1x3e+1x4e+1x3o+1x3o+1x2e+1x3e+1x4e+1x1o+1x2o+1x3o+1x4o+1x5o+1x2e+1x3e+1x4e+1x2e+1x3e+1x4e+1x1o+1x2o+1x3o+1x4o+1x5o+1x0e+1x1e+1x2e+1x3e+1x4e+1x5e+1x6e+1x0e+1x1e+1x2e+1x3e+1x4e+1x5e+1x6e',
    num_block=3,
    r_max=26.0,
    use_sc=True,
    no_parity=False,
    use_sbf=False,
    only_ij=False,
    if_sort_irreps=False
)
