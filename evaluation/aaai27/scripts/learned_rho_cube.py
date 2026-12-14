#!/usr/bin/env python3
"""Camera-ready learned-rho rows from the real-space cube campaigns.

The review-version learned-density rows injected predictions through ABACUS's binary CHARGE-DENSITY.restart,
and the review EdenGNN branch built its graphs without periodic boundaries. The camera-ready rows re-inject
real-space chg.cube files (same ABACUS build, INPUT physics, STRU, KPT and MPI layout as the SAD runs):
  charge3net_tcd  <- direct Charge3Net-E3, same checkpoint (step 99,935)          learned_rho_c3_direct_cube.csv
  edengnn_dcd     <- periodic EdenGNN residual, step 297,420                    learned_rho_edengnn_cube.csv
  charge3net_dcd  <- residual Charge3Net-E3, final step 300,000                 learned_rho_c3_residual_cube.csv
Each CSV is collected by collect_learned_rho_cube.py from the campaign's reconciled raw_scf.csv.

    cd evaluation/aaai27/results
    python ../scripts/learned_rho_cube.py final_state_all.csv init_overhead.csv c3_inference_time.csv oracle_density_cube.csv \
        learned_rho_c3_direct_cube.csv learned_rho_edengnn_cube.csv learned_rho_c3_residual_cube.csv \
        native/rho_native_cube1992.csv final_state_camera_ready.csv
    python ../scripts/e4_residual.py final_state_camera_ready.csv

Prints (1) Table 3 rows for review and camera-ready injection: population = 1,999 crystals of final_state_all.csv paired
with their unchanged SAD runs, crystals absent from a campaign count as not converged, T = GE iteration times + INIT SCF;
(2) the review-version Table A4 for direct Charge3Net-E3 (recorded inference; the camera-ready end-to-end
column and Table A4 come from e2e_camera_ready.py); (3) final-state agreement over all strict pairs with the
oracle-rho and learned-rho rows replaced by their cube runs; (4) Table 2 density block (full-grid error averaged over the
1,992 crystals with a SAD cube, reference = the SAD superposition rho_SAD from which the default run starts; the pooled
value, per-crystal error weighted by reference L1 mass N_elec * n_grid / V, is printed for reference; columns of
rho_native_cube1992.csv) and per-crystal native error
versus SCF outcome; (5) writes final_state_camera_ready.csv (final_state_all.csv with the four rho cases replaced by their
cube runs; crystals without a cube run are marked not converged; extra column model_init_s = INIT SCF of the run)
for e4_residual.py, e6_bootstrap.py and e2e_camera_ready.py.
"""
import csv, math, statistics as st, sys


def q(xs, p):  # linear-interpolation quantile, identical to analyze.q
    xs = sorted(xs); k = (len(xs) - 1) * p; f = math.floor(k); c = math.ceil(k)
    return xs[f] if f == c else xs[f] + (xs[c] - xs[f]) * (k - f)


fsa, ini, inf, ocube, c3d, eden, c3r, nat, out = sys.argv[1:10]
rows = list(csv.DictReader(open(fsa)))
init = {(r['case'], r['material_id']): r for r in csv.DictReader(open(ini))}
tinf = {r['material_id']: float(r['gpu_time_s']) for r in csv.DictReader(open(inf))}
CUBE = {'oracle_density': ocube, 'charge3net_tcd': c3d, 'edengnn_dcd': eden, 'charge3net_dcd': c3r}
cube = {c: {r['material_id']: r for r in csv.DictReader(open(p))} for c, p in CUBE.items()}
base = {}
for r in rows:
    base.setdefault(r['case'], {})[r['material_id']] = r
for c in CUBE:
    assert len(base[c]) == 1999 and set(cube[c]) <= set(base[c]), c


def review(c, m):
    b = base[c][m]
    return dict(conv=b['model_converged'] == 'True', loops=int(b['model_loops'] or 0), t=float(b['model_time_s'] or 0),
                init=float(init[(c, m)]['model_init_s'] or 0), etot=b['m_etot'], gap=b['m_gap'], ef=b['m_efermi'])


def cubed(c, m):
    x = cube[c].get(m)
    if not x or x['converged'] != 'True':
        return dict(conv=False, loops=0, t=0.0, init=0.0, etot='', gap='', ef='')
    assert x['nat'] == base[c][m]['r_nat'], (c, m)
    return dict(conv=True, loops=int(x['loops']), t=float(x['time_s']), init=float(x['init_s']),
                etot=x['etot_ev'], gap=x['gap_ev'], ef=x['efermi_ev'])


def pairs(c, get):
    conv, out = [], []
    for m, b in base[c].items():
        x = get(c, m)
        if not x['conv']:
            continue
        conv.append(x['loops'])
        if b['reference_converged'] == 'True':
            ts = float(b['reference_time_s']) + float(init[(c, m)]['reference_init_s'])
            out.append(dict(m=m, dI=int(b['reference_loops']) - x['loops'], tS=ts, tM=x['t'] + x['init'],
                            loop=float(b['reference_time_s']) / x['t']))
    return conv, out


def table3(c, label, get):
    conv, P = pairs(c, get)
    dI = [p['dI'] for p in P]; fast = sum(d > 0 for d in dI)
    print(f"{c} {label} | {len(conv)}/1999 = {100 * len(conv) / 1999:.2f}% | {st.median(conv):g} | "
          f"{st.median(dI):+g} [{q(dI, .25):+g},{q(dI, .75):+g}] | {fast}/{len(P)} ({100 * fast / len(P):.1f}) | "
          f"{st.median(p['tS'] / p['tM'] for p in P):.3f}x | {st.median(p['loop'] for p in P):.3f}x")


def a4(c, label, get):
    _, P = pairs(c, get)
    P = [p for p in P if p['m'] in tinf]
    tS = [p['tS'] for p in P]; tM = [p['tM'] for p in P]; tI = [tinf[p['m']] for p in P]
    e2e = [a / (b + i) for a, b, i in zip(tS, tM, tI)]
    print(f"{c} {label}: n={len(P)} | T_SAD {st.median(tS):.0f} | T_ML {st.median(tM):.0f} | T_inf {st.median(tI):.0f} | "
          f"S_T {st.median(a / b for a, b in zip(tS, tM)):.3f}x | end-to-end {st.median(e2e):.3f}x | "
          f"aggregate {sum(tS) / (sum(tM) + sum(tI)):.3f}x | faster {100 * sum(x > 1 for x in e2e) / len(e2e):.0f}%")


def agreement(label, get):
    n = 0; de = dg = df = 0.0
    for r in rows:
        if r['case'] in CUBE:
            x = get(r['case'], r['material_id']); mc, me, mg, mf = x['conv'], x['etot'], x['gap'], x['ef']
        else:
            mc, me, mg, mf = r['model_converged'] == 'True', r['m_etot'], r['m_gap'], r['m_efermi']
        if not (mc and r['reference_converged'] == 'True' and me and r['r_etot']):
            continue
        n += 1
        de = max(de, abs(float(me) - float(r['r_etot'])) / int(r['r_nat']) * 1e3)
        if mg and r['r_gap']: dg = max(dg, abs(float(mg) - float(r['r_gap'])) * 1e3)
        if mf and r['r_efermi']: df = max(df, abs(float(mf) - float(r['r_efermi'])) * 1e3)
    print(f"{label} | {n} | {de:.2e} | {dg:.3f} | {df:.3f}")


print('# Table 3, rho rows')
print('case injection | conv | med I | med dI [IQR] | faster pairs (%) | S_T (GE + INIT) | GE only')
for c in CUBE:
    table3(c, 'review (binary restart)', review)
    table3(c, 'camera-ready (cube)', cubed)
print('\n# Review-version Table A4, direct Charge3Net-E3, with the recorded 4-GPU inference times of c3_inference_time.csv\n'
      '# (seconds, medians; T includes INIT). Superseded: the camera-ready Table A4 is e2e_camera_ready.py')
a4('charge3net_tcd', 'review', review)
a4('charge3net_tcd', 'camera-ready', cubed)
print('\n# Timing control: direct Charge3Net-E3, same checkpoint, crystals with identical iteration counts in both campaigns')
same = [m for m, x in cube['charge3net_tcd'].items() if x['converged'] == 'True' and base['charge3net_tcd'][m]['model_converged'] == 'True'
        and int(x['loops']) == int(base['charge3net_tcd'][m]['model_loops'])]
both = [m for m, x in cube['charge3net_tcd'].items() if x['converged'] == 'True' and base['charge3net_tcd'][m]['model_converged'] == 'True']
r = [float(cube['charge3net_tcd'][m]['time_s']) / float(base['charge3net_tcd'][m]['model_time_s']) for m in same]
print(f"identical iteration count: {len(same)}/{len(both)}; cube/review loop time median {st.median(r):.3f} "
      f"[IQR {q(r, .25):.3f}, {q(r, .75):.3f}], p10 {q(r, .1):.3f}; aggregate "
      f"{sum(float(cube['charge3net_tcd'][m]['time_s']) for m in same) / sum(float(base['charge3net_tcd'][m]['model_time_s']) for m in same):.3f}")

print('\n# Final-state agreement, all 12 cases (strict pairs with a final energy)')
print('set | pairs | max |dE| meV/atom | max |d gap| meV | max |d E_F| meV')
agreement('review', review)
agreement('camera-ready (rho rows from cubes)', cubed)

print('\n# Table 2 density block (1,992 crystals; full-grid error, mean over crystals; ratio = rho_SAD error / model error;'
      '\n# pooled = weighted by reference L1 mass, for reference)')
N = list(csv.DictReader(open(nat)))
w = [float(r['ref_nelec']) * float(r['grid_points']) / float(r['volume_A3']) for r in N]
COLS = [('sad', 'SAD superposition rho_SAD'), ('electrafi', 'ELECTRAFI-rho (review export)'), ('c3_direct', 'Charge3Net-E3-rho'),
        ('c3_residual', 'Charge3Net-E3-drho'), ('edengnn_residual', 'EdenGNN-drho')]
pooled = {c: sum(float(r[c]) * x for r, x in zip(N, w)) / sum(w) / 100 for c, _ in COLS}
mean = {c: sum(float(r[c]) for r in N) / len(N) / 100 for c, _ in COLS}
for c, label in COLS:
    print(f"{label:32s} {mean[c]:.4e}  x{mean['sad'] / mean[c]:.2f}  | pooled {pooled[c]:.4e}  x{pooled['sad'] / pooled[c]:.2f}")

print('\n# Per-crystal native error vs SCF outcome on strict pairs (camera-ready rows)')
print('case | n | Spearman(err, I_init/I_SAD) | frac err < rho_SAD | frac faster among those')


def rank(xs):
    o = sorted(range(len(xs)), key=lambda i: xs[i]); rk = [0.0] * len(xs); i = 0
    while i < len(xs):
        j = i
        while j + 1 < len(xs) and xs[o[j + 1]] == xs[o[i]]: j += 1
        for k in range(i, j + 1): rk[o[k]] = (i + j) / 2 + 1
        i = j + 1
    return rk


def spearman(a, b):
    ra, rb = rank(a), rank(b); ma, mb = st.mean(ra), st.mean(rb)
    num = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    return num / math.sqrt(sum((x - ma) ** 2 for x in ra) * sum((y - mb) ** 2 for y in rb))


byid = {r['material_id']: r for r in N}
for c, col in (('electrafi_rho_direct', 'electrafi'), ('charge3net_tcd', 'c3_direct'), ('charge3net_dcd', 'c3_residual'), ('edengnn_dcd', 'edengnn_residual')):
    e, ratio, beat, fast = [], [], [], []
    for m, b in base[c].items():
        x = cubed(c, m) if c in CUBE else review(c, m)
        if not x['conv'] or b['reference_converged'] != 'True' or m not in byid: continue
        e.append(float(byid[m][col])); ratio.append(x['loops'] / int(b['reference_loops']))
        beat.append(float(byid[m][col]) < float(byid[m]['sad'])); fast.append(x['loops'] < int(b['reference_loops']))
    fb = [f for f, bb in zip(fast, beat) if bb]
    print(f"{c} | {len(e)} | {spearman(e, ratio):+.3f} | {sum(beat) / len(beat):.3f} | {sum(fb) / len(fb):.3f}")

F = list(rows[0]) + ['model_init_s']  # INIT SCF of the run in this row (cube runs: their own INIT)
with open(out, 'w', newline='') as f:
    wr = csv.DictWriter(f, fieldnames=F, lineterminator='\n'); wr.writeheader()
    for r in rows:
        r = dict(r)
        if r['case'] in CUBE:
            x = cubed(r['case'], r['material_id']); y = cube[r['case']].get(r['material_id'], {})
            r.update(model_converged=str(x['conv']), model_loops=str(x['loops']) if x['conv'] else '',
                     model_time_s=str(x['t']) if x['conv'] else '', m_etot=x['etot'], m_gap=x['gap'], m_efermi=x['ef'],
                     m_nat=y.get('nat', '') if x['conv'] else '', m_drho1=y.get('drho1', '') if x['conv'] else '',
                     m_nelec='', m_conv=str(x['conv']), model_init_s=str(x['init']) if x['conv'] else '')
        else:
            r['model_init_s'] = init[(r['case'], r['material_id'])]['model_init_s']
        wr.writerow(r)
print(f'\nwrote {out}')
