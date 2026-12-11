#!/usr/bin/env python3
"""E5: dose-response of SCF outcome along s* -> s_hat for rho, D, H on the 100-crystal sample (local)."""
import csv, statistics as st, sys
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
from analyze import q
ids = {l.strip() for l in open('e5_sample.ids') if l.strip()}
main = {(r['case'], r['material_id']): r for r in csv.DictReader(open('final_state_all.csv'))}
e5 = {(r['case'], r['material_id']): r for r in csv.DictReader(open(sys.argv[1]))}
TAGS = {'rho': ('oracle_density', 'charge3net_tcd'), 'dm': ('oracle_dm', 'hamgnn_dm_direct'),
        'h': ('oracle_h', 'hamgnn_h_direct')}
print('tag | alpha | conv | n pairs | med I | med dI [IQR] | faster % | med loop spd | max |dE| meV/at')
for tag, (orc, lrn) in TAGS.items():
    for a in [0, 0.1, 0.25, 0.5, 1]:
        conv = pairs = 0; I, dI, spd, dE = [], [], [], []
        for mid in ids:
            ref = main.get(('charge3net_tcd', mid))
            if a == 0 or a == 1:
                r = main.get((orc if a == 0 else lrn, mid))
                ok = r and r['model_converged'] == 'True'; loops = r and r['model_loops']; tm = r and r['model_time_s']
                et = r and r['m_etot']
            else:
                r = e5.get((f'e5_{tag}_a{int(round(a*100)):03d}', mid))
                ok = r and r['converged'] == 'True'; loops = r and r['loops']; tm = r and r['time_s']; et = r and r['etot']
            if not ok:
                continue
            conv += 1
            if ref['reference_converged'] != 'True' or not loops:
                continue
            pairs += 1; li = float(loops); I.append(li); dI.append(float(ref['reference_loops']) - li)
            if tm:
                spd.append(float(ref['reference_time_s']) / float(tm))
            if et and ref['r_etot']:
                dE.append(abs(float(et) - float(ref['r_etot'])) / int(ref['r_nat']) * 1000)
        if not dI:
            print(f"{tag} | {a} | {conv}/{len(ids)} | 0 | (pending)"); continue
        print(f"{tag} | {a} | {conv}/{len(ids)} | {pairs} | {st.median(I):.0f} | {st.median(dI):+.0f} [{q(dI,.25):+.0f},{q(dI,.75):+.0f}] | "
              f"{100*sum(x > 0 for x in dI)/len(dI):.0f} | {st.median(spd):.2f}x | {max(dE) if dE else float('nan'):.1e}")
