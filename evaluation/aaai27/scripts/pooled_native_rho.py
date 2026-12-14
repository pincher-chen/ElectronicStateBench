#!/usr/bin/env python3
"""Pooled full-grid density error (sum|drho| / sum|rho|) from per-crystal ratios, weighted by the
reference L1 mass N_elec * n_grid / V (validated on the review-version Charge3Net and SAD globals).
Volumes and ELECTRAFI per-crystal errors: ELECTRAFI CHGCAR cells and file names; N_elec: Charge3Net manifest; n_grid: sad_native.csv grid_points."""
import glob, os, re, sys
import numpy as np, pandas as pd
E = sys.argv[1]; W = sys.argv[2]
rows = []
for p in glob.glob(E + '/runs/eval/electrafi_hcd_full_epoch028_pred_chgcar_test1999_1gpu/pred_dens/test/*.CHGCAR'):
    m = re.match(r'^(agm\d+)_.*_([0-9.eE-]+)_test_\d+\.CHGCAR$', os.path.basename(p))
    with open(p) as f: L = [next(f) for _ in range(5)]
    a = np.array([[float(x) for x in L[i].split()] for i in (2, 3, 4)]) * float(L[1])
    rows.append((m.group(1), abs(np.linalg.det(a)), 100 * float(m.group(2))))
vol = pd.DataFrame(rows, columns=['material_id', 'V', 'electrafi'])
man = pd.read_csv(E + '/inference/outputs/rho/charge3net_tcd_direct_test1999/manifest.csv')[['sample', 'ref_nelec']].rename(columns={'sample': 'material_id'})
sad = pd.read_csv(W + '/sad_native.csv')[['material_id', 'sad_epsilon_mae_percent', 'grid_points']]
df = sad.merge(vol, on='material_id').merge(man, on='material_id')
for tag in ['c3d', 'eden', 'c3r']:
    q = pd.read_csv(f'{W}/{tag}_qa.csv')[['material_id', 'native_epsilon_mae_percent']].rename(columns={'native_epsilon_mae_percent': tag})
    df = df.merge(q, on='material_id')
w = df.ref_nelec * df.grid_points / df.V
print('n =', len(df))
for col in ['sad_epsilon_mae_percent', 'electrafi', 'c3d', 'eden', 'c3r']:
    print(f'{col:26s} pooled={np.sum(df[col] * w) / np.sum(w) / 100:.4e}  macro={df[col].mean() / 100:.4e}')
out = df.rename(columns={'V': 'volume_A3', 'sad_epsilon_mae_percent': 'sad', 'c3d': 'c3_direct', 'c3r': 'c3_residual', 'eden': 'edengnn_residual'})
out = out[['material_id', 'ref_nelec', 'grid_points', 'volume_A3', 'sad', 'electrafi', 'c3_direct', 'c3_residual', 'edengnn_residual']]
out.sort_values('material_id').to_csv(W + '/rho_native_cube1992.csv', index=False, float_format='%.10g')
print('wrote rho_native_cube1992.csv (percent errors)')
