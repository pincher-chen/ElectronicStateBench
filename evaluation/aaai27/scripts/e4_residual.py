#!/usr/bin/env python3
"""E4a: first-iteration SCF density residual (ABACUS 'Electron density deviation', iter 1) vs SCF outcome."""
import csv, math, statistics as st, sys
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
from analyze import spearman, q

rows = [r for r in csv.DictReader(open(sys.argv[1]))
        if r['model_converged'] == 'True' and r['reference_converged'] == 'True'
        and r['m_drho1'] and r['r_drho1'] and r['model_loops'] and r['reference_loops']]
cases = sorted({r['case'] for r in rows})
print('case | n | median drho1 (init) | median drho1 (SAD) | frac drho1<SAD | med dI | Spearman(drho1, I_init/I_SAD) | Spearman(log drho1 ratio vs SAD, ratio)')
pool_x, pool_y, model_lvl = [], [], []
for c in cases:
    rr = [r for r in rows if r['case'] == c]
    d = [float(r['m_drho1']) for r in rr]; s = [float(r['r_drho1']) for r in rr]
    ratio = [float(r['model_loops']) / float(r['reference_loops']) for r in rr]
    dI = [float(r['reference_loops']) - float(r['model_loops']) for r in rr]
    rel = [math.log10(a / b) for a, b in zip(d, s)]
    print(f"{c} | {len(rr)} | {st.median(d):.2e} | {st.median(s):.2e} | {sum(a < b for a, b in zip(d, s))/len(d):.3f} | "
          f"{st.median(dI):+.0f} | {spearman(d, ratio):+.3f} | {spearman(rel, ratio):+.3f}")
    if not c.startswith('oracle'):
        pool_x += rel; pool_y += ratio; model_lvl.append((c, st.median(rel), st.median(dI)))
print(f"\npooled over 9 learned initializers: n={len(pool_x)}, Spearman(log drho1/drho1_SAD, I_init/I_SAD) = {spearman(pool_x, pool_y):+.3f}")
print('model level (median log10 drho1 ratio, median dI):')
for c, a, b in sorted(model_lvl, key=lambda x: x[1]):
    print(f"  {c:26s} {a:+.2f} {b:+.0f}")
print('model-level Spearman:', f"{spearman([x[1] for x in model_lvl], [x[2] for x in model_lvl]):+.3f}")
