#!/usr/bin/env python3
"""Table 3 timing with the interface initialization included (camera-ready definition of T).

The released SCF-loop time T_GE sums the per-iteration GE times only. Injected H needs an initial
generalized eigensolve and injected D a charge reconstruction before the first iteration; ABACUS
logs this as 'INIT SCF' (check_init_overhead.py extracts it into init_overhead.csv). This script
reports the SCF speedup T_SAD / T_init with and without that step on strict converged pairs.

    cd evaluation/aaai27/results && python ../scripts/summarize_init_overhead.py final_state_all.csv init_overhead.csv
"""
import csv, os, statistics as st, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

rows = {(r['case'], r['material_id']): r for r in csv.DictReader(open(sys.argv[1]))
        if r['model_converged'] == 'True' and r['reference_converged'] == 'True'
        and r['model_time_s'] and r['reference_time_s']}
init = {(r['case'], r['material_id']): r for r in csv.DictReader(open(sys.argv[2]))}
print('case | n | med init_model s | med init_SAD s | med init/T_model | spd (GE only) | spd (incl. INIT SCF) | aggregate GE / incl')
for c in sorted({k[0] for k in rows}):
    keys = [k for k in rows if k[0] == c and k in init and init[k]['model_init_s'] and init[k]['reference_init_s']]
    tm = [float(rows[k]['model_time_s']) for k in keys]
    ts = [float(rows[k]['reference_time_s']) for k in keys]
    im = [float(init[k]['model_init_s']) for k in keys]
    i_s = [float(init[k]['reference_init_s']) for k in keys]
    ge = [s / m for s, m in zip(ts, tm)]
    inc = [(s + b) / (m + a) for s, m, a, b in zip(ts, tm, im, i_s)]
    print(f"{c} | {len(keys)} | {st.median(im):.2f} | {st.median(i_s):.2f} | {st.median([a / m for a, m in zip(im, tm)]):.3f} | "
          f"{st.median(ge):.3f}x | {st.median(inc):.3f}x | {sum(ts) / sum(tm):.3f}/{(sum(ts) + sum(i_s)) / (sum(tm) + sum(im)):.3f}")
