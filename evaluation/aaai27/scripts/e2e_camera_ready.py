#!/usr/bin/env python3
"""Camera-ready Table 3 end-to-end speedup column and Table A4.

    cd evaluation/aaai27/results
    python ../scripts/e2e_camera_ready.py final_state_camera_ready.csv init_overhead.csv inference_time_camera_ready.csv

S_T   = T_SAD / T_init                         (Table 3 "SCF spd.": GE iterations + INIT SCF, inference excluded)
S_E2E = T_SAD / (T_init + T_inf + T_ref)       (Table 3 "E2E spd.")
T_inf: per-structure GPU inference time (inference_time_camera_ready.csv, from collect_inference_time.py): the record of
       the inference run that produced each injected prediction.
T_ref: residual reference generation. rho_SAD and H0 are by-products of solver initialization, so T_ref is the SAD run's
       INIT time; D0 additionally needs one SCF step, so for residual D T_ref = INIT + the SAD run's mean iteration time.
"""
import csv, math, statistics as st, sys


def q(xs, p):
    xs = sorted(xs); k = (len(xs) - 1) * p; f = math.floor(k); c = math.ceil(k)
    return xs[f] if f == c else xs[f] + (xs[c] - xs[f]) * (k - f)


fsa, ini, inf = sys.argv[1:4]
rows = list(csv.DictReader(open(fsa)))
init = {(r['case'], r['material_id']): r for r in csv.DictReader(open(ini))}
tinf = {}
for r in csv.DictReader(open(inf)):
    tinf.setdefault(r['case'], {})[r['material_id']] = float(r['gpu_time_s'])
CASES = [('electrafi_rho_direct', False, False), ('charge3net_tcd', False, False), ('charge3net_dcd', True, False),
         ('edengnn_dcd', True, False), ('hamgnn_dm_direct', False, False), ('hamgnn_dm_delta_updated', True, True),
         ('hamgnn_h_direct', False, False), ('deephe3_h_direct', False, False), ('nextham_h_delta', True, False)]
# (case, residual, residual reference needs one SCF step)
print('case | strict pairs | S_T | S_E2E (median) | aggregate | faster end to end | T_SAD | T_init | T_inf | note')
for c, residual, one_step in CASES:
    P = []
    for r in rows:
        if r['case'] != c or r['model_converged'] != 'True' or r['reference_converged'] != 'True':
            continue
        m = r['material_id']; i = init[(c, m)]
        ts = float(r['reference_time_s']) + float(i['reference_init_s'])
        tm = float(r['model_time_s']) + float(r['model_init_s'])  # this run's GE iterations + its own INIT SCF
        ti = tinf[c].get(m)
        if ti is None:
            raise SystemExit(f'missing inference time: {c} {m}')
        tr = float(i['reference_init_s']) if residual else 0.0
        if one_step:
            tr += float(r['reference_time_s']) / int(r['reference_loops'])
        P.append((ts, tm, ti, tr))
    sT = [a / b for a, b, _, _ in P]; e = [a / (b + x + y) for a, b, x, y in P]
    agg = sum(p[0] for p in P) / sum(p[1] + p[2] + p[3] for p in P)
    note = f"T_ref median {st.median(p[3] for p in P):.2f} s" if residual else ''
    print(f"{c} | {len(P)} | {st.median(sT):.3f}x | {st.median(e):.3f}x | {agg:.3f}x | "
          f"{100 * sum(x > 1 for x in e) / len(e):.0f}% | {st.median(p[0] for p in P):.0f} [{q([p[0] for p in P], .25):.0f}, {q([p[0] for p in P], .75):.0f}] | "
          f"{st.median(p[1] for p in P):.0f} [{q([p[1] for p in P], .25):.0f}, {q([p[1] for p in P], .75):.0f}] | "
          f"{st.median(p[2] for p in P):.1f} [{q([p[2] for p in P], .25):.1f}, {q([p[2] for p in P], .75):.1f}] | {note}")
