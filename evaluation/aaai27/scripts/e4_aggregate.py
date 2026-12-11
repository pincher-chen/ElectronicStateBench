#!/usr/bin/env python3
"""E4b: correlate physically constrained D/H errors with per-crystal SCF outcome; compare against native MAE."""
import csv, glob, math, statistics as st, sys
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
from analyze import spearman, q, NATIVE

out_rows = {(r['case'], r['material_id']): r for r in csv.DictReader(open('final_state_all.csv'))
            if r['model_converged'] == 'True' and r['reference_converged'] == 'True'}
met = []
for f in sorted(glob.glob('e4_metrics_0*.csv')):
    met += list(csv.DictReader(open(f)))
errs = [m for m in met if m.get('error')]
print(f"metric rows {len(met)}, rows with error {len(errs)}; crystals {len({m['material_id'] for m in met})}")
for e in errs[:5]:
    print('  error', e['case'], e['material_id'], e['error'][:150])
mc = [float(m['map_check']) for m in met if m.get('map_check')]
ne = [abs(float(m['ne_star']) - round(float(m['ne_star']))) for m in met if m.get('ne_star')]
print(f"validation: max npz-vs-CSR D* Gamma diff {max(mc):.1e}; max |Ne*-round(Ne*)| {max(ne):.1e}; "
      f"max oracle D-vs-H subspace dist {max(float(m['subspace_DH_star']) for m in met if m.get('subspace_DH_star')):.1e}")
idem_star = {m['material_id']: float(m['idem_star']) for m in met if m.get('idem_star')}
print(f"oracle D* Gamma idempotency (smearing/metals): median {st.median(idem_star.values()):.3f}")

METRICS = {'D': ['ne_err', 'idem', 'occ_violation', 'subspace', 'ortho_frob'],
           'H': ['subspace', 'n_ghost', 'eig_mae_shifted_eV', 'gap_gamma_err_eV']}
pool_sub, pool_ratio = [], []
for case in ['hamgnn_dm_direct', 'hamgnn_dm_delta_updated', 'hamgnn_h_direct', 'deephe3_h_direct', 'nextham_h_delta']:
    kind = 'D' if '_dm_' in case else 'H'
    rows = [m for m in met if m['case'] == case and not m.get('error') and (case, m['material_id']) in out_rows]
    o = [out_rows[(case, m['material_id'])] for m in rows]
    ratio = [float(r['model_loops']) / float(r['reference_loops']) for r in o]
    nat = NATIVE[case][0]
    keep = [i for i, m in enumerate(rows) if m['material_id'] in nat]
    mae_rho = spearman([nat[rows[i]['material_id']] for i in keep], [ratio[i] for i in keep])
    print(f"\n{case} (n={len(rows)}): Spearman with I_init/I_SAD; native MAE {mae_rho:+.3f}")
    for k in METRICS[kind]:
        v = [float(m[k]) for m in rows]
        print(f"  {k:20s} median {st.median(v):.3g} [IQR {q(v,.25):.3g}, {q(v,.75):.3g}]  Spearman {spearman(v, ratio):+.3f}")
    if kind == 'H':
        g = [int(float(m['n_ghost'])) for m in rows]
        print(f"  crystals with >=1 ghost state: {sum(x > 0 for x in g)}/{len(g)} ({sum(x > 0 for x in g)/len(g):.1%})")
    pool_sub += [float(m['subspace']) for m in rows]; pool_ratio += ratio
print(f"\npooled D+H learned (n={len(pool_sub)}): Spearman(subspace distance, I_init/I_SAD) {spearman(pool_sub, pool_ratio):+.3f}")
