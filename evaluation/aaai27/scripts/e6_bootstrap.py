#!/usr/bin/env python3
"""E6 (proxy): crystal-level bootstrap CIs for median dI, faster fraction and median SCF-loop speedup."""
import csv, random, statistics as st, sys
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
from analyze import q

B = 2000
rows = [r for r in csv.DictReader(open(sys.argv[1]))
        if r['model_converged'] == 'True' and r['reference_converged'] == 'True' and r['model_loops'] and r['reference_loops']]
cases = ['charge3net_tcd', 'electrafi_rho_direct', 'charge3net_dcd', 'edengnn_dcd', 'hamgnn_dm_direct',
         'hamgnn_dm_delta_updated', 'hamgnn_h_direct', 'deephe3_h_direct', 'nextham_h_delta']
rng = random.Random(20261027)
print(f'case | n | median dI [95% CI] | faster % [95% CI] | median loop spd [95% CI]  (bootstrap B={B} over crystals)')
for c in cases:
    rr = [r for r in rows if r['case'] == c]
    dI = [float(r['reference_loops']) - float(r['model_loops']) for r in rr]
    sp = [float(r['reference_time_s']) / float(r['model_time_s']) for r in rr]
    n = len(dI); bm, bf, bs = [], [], []
    for _ in range(B):
        idx = [rng.randrange(n) for _ in range(n)]
        d = [dI[i] for i in idx]; s = [sp[i] for i in idx]
        bm.append(st.median(d)); bf.append(100 * sum(x > 0 for x in d) / n); bs.append(st.median(s))
    print(f"{c} | {n} | {st.median(dI):+.0f} [{q(bm,.025):+.1f}, {q(bm,.975):+.1f}] | "
          f"{100*sum(x>0 for x in dI)/n:.1f} [{q(bf,.025):.1f}, {q(bf,.975):.1f}] | "
          f"{st.median(sp):.3f} [{q(bs,.025):.3f}, {q(bs,.975):.3f}]")
