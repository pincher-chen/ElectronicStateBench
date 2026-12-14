#!/usr/bin/env python3
"""Camera-ready oracle-rho ("True charge density") results from the real-space cube restart campaign.

The review-version oracle-rho row injected the converged density through ABACUS's binary
CHARGE-DENSITY.restart file, which did not reproduce the converged density exactly (first-step density
deviation ~1e-5; median 3 iterations, 5.29x). The camera-ready row re-injects the same converged density
as a real-space chg.cube (oracle_density_cube.csv, collected by collect_oracle_rho_cube.py): same ABACUS
build, INPUT physics, STRU, KPT and MPI layout; first-step deviation <= 1e-7.

    cd evaluation/aaai27/results
    python ../scripts/oracle_rho_cube.py final_state_all.csv init_overhead.csv oracle_density_cube.csv e5_sample.ids

Prints, for the review (binary restart) and camera-ready (cube) injection:
  1. the Table 3 row: population = the 1,999 oracle_density crystals of final_state_all.csv, paired with
     their unchanged SAD runs; crystals absent from the cube campaign count as not converged;
     T = sum of GE iteration times + INIT SCF (camera-ready definition, as summarize_init_overhead.py);
  2. the final-state agreement sentence (analyze.py section E3) with the oracle-rho rows replaced;
  3. Table A5, alpha = 0 for rho on the 100 interpolation crystals (e5_analyze.py convention).
"""
import csv, math, statistics as st, sys


def q(xs, p):  # linear-interpolation quantile, identical to analyze.q
    xs = sorted(xs); k = (len(xs) - 1) * p; f = math.floor(k); c = math.ceil(k)
    return xs[f] if f == c else xs[f] + (xs[c] - xs[f]) * (k - f)


fsa, ini, cub, e5ids = sys.argv[1:5]
rows = list(csv.DictReader(open(fsa)))
base = {r['material_id']: r for r in rows if r['case'] == 'oracle_density'}
init = {r['material_id']: r for r in csv.DictReader(open(ini)) if r['case'] == 'oracle_density'}
cube = {r['material_id']: r for r in csv.DictReader(open(cub))}
ids5 = {l.strip() for l in open(e5ids) if l.strip()}
assert len(base) == 1999 and set(cube) <= set(base) and ids5 <= set(base)


def binary(m):
    b = base[m]
    return dict(conv=b['model_converged'] == 'True', loops=int(b['model_loops'] or 0), t=float(b['model_time_s'] or 0),
                init=float(init[m]['model_init_s'] or 0), etot=b['m_etot'], gap=b['m_gap'], ef=b['m_efermi'])


def cubed(m):
    c = cube.get(m)
    if not c or c['converged'] != 'True':
        return dict(conv=False, loops=0, t=0.0, init=0.0, etot='', gap='', ef='')
    assert c['nat'] == base[m]['r_nat'], m
    return dict(conv=True, loops=int(c['loops']), t=float(c['time_s']), init=float(c['init_s']),
                etot=c['etot_ev'], gap=c['gap_ev'], ef=c['efermi_ev'])


def table3(label, get):
    conv, pairs = [], []
    for m, b in base.items():
        x = get(m)
        if not x['conv']:
            continue
        conv.append(x['loops'])
        if b['reference_converged'] == 'True':
            ts = float(b['reference_time_s']) + float(init[m]['reference_init_s'])
            pairs.append((int(b['reference_loops']) - x['loops'], ts / (x['t'] + x['init']), float(b['reference_time_s']) / x['t'], x['init']))
    dI = [p[0] for p in pairs]; fast = sum(d > 0 for d in dI)
    print(f"{label} | {len(conv)}/{len(base)} = {100 * len(conv) / len(base):.2f}% | {st.median(conv):g} | "
          f"{st.median(dI):+g} [{q(dI, .25):+g},{q(dI, .75):+g}] | {fast}/{len(pairs)} ({100 * fast / len(pairs):.1f}) | "
          f"{st.median(p[1] for p in pairs):.3f}x | {st.median(p[2] for p in pairs):.3f}x | {st.median(p[3] for p in pairs):.2f}")


def agreement(label, get, only_oracle):
    n = 0; de = dg = df = 0.0
    for r in rows:
        if only_oracle and r['case'] != 'oracle_density':
            continue
        if r['case'] == 'oracle_density':
            x = get(r['material_id']); mc, me, mg, mf = x['conv'], x['etot'], x['gap'], x['ef']
        else:
            mc, me, mg, mf = r['model_converged'] == 'True', r['m_etot'], r['m_gap'], r['m_efermi']
        if not (mc and r['reference_converged'] == 'True' and me and r['r_etot']):
            continue
        n += 1
        de = max(de, abs(float(me) - float(r['r_etot'])) / int(r['r_nat']) * 1e3)
        if mg and r['r_gap']: dg = max(dg, abs(float(mg) - float(r['r_gap'])) * 1e3)
        if mf and r['r_efermi']: df = max(df, abs(float(mf) - float(r['r_efermi'])) * 1e3)
    print(f"{label} | {n} | {de:.2e} | {dg:.3f} | {df:.3f}")


def a0(label, get):
    conv = 0; I, dI = [], []
    for m in ids5:
        x = get(m); b = base[m]
        if not x['conv']:
            continue
        conv += 1
        if b['reference_converged'] != 'True':
            continue
        I.append(x['loops']); dI.append(int(b['reference_loops']) - x['loops'])
    print(f"{label} | {conv}/{len(ids5)} | {st.median(I):.0f} | {st.median(dI):+.0f} [{q(dI, .25):+.0f},{q(dI, .75):+.0f}] | "
          f"{100 * sum(d > 0 for d in dI) / len(dI):.0f}")


print('# Table 3, oracle rho')
print('injection | conv | med I | med dI [IQR] | faster pairs (%) | S_T (GE + INIT) | GE only | med model INIT s')
table3('binary restart (review)', binary)
table3('real-space cube (camera-ready)', cubed)
miss = sorted(set(base) - {m for m in cube if cube[m]['converged'] == 'True'})
print(f"not converged in the cube campaign: {len(miss)}; SAD converged for: {[m for m in miss if base[m]['reference_converged'] == 'True']}")
print('\n# Final-state agreement (strict pairs with a final energy)')
print('set | pairs | max |dE| meV/atom | max |d gap| meV | max |d E_F| meV')
agreement('oracle rho, binary restart', binary, True)
agreement('oracle rho, cube', cubed, True)
agreement('all 12 cases, review', binary, False)
agreement('all 12 cases, camera-ready', cubed, False)
print('\n# Table A5, rho at alpha = 0 (100 interpolation crystals)')
print('injection | conv | med I | med dI [IQR] | faster %')
a0('binary restart (review)', binary)
a0('real-space cube (camera-ready)', cubed)
