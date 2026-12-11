#!/usr/bin/env python3
"""E1/E2/E3 rebuttal analyses from final_state_all.csv + per-sample native errors (pure Python)."""
import csv, math, os, re, statistics as st, sys

HERE = os.path.dirname(os.path.abspath(__file__))
# Released inputs live in ../results (override with ESB_AAAI27_RESULTS).
RES = os.environ.get('ESB_AAAI27_RESULTS', os.path.join(HERE, '..', 'results'))
NAT = os.path.join(RES, 'native')
C3_INF_S = 4 * (16200.0 / 1833)  # GPU-s per structure, from watcher throughput (4 GPUs, 22:45->03:15, 1833 done)

def q(xs, p):
    xs = sorted(xs); k = (len(xs) - 1) * p; f = math.floor(k); c = math.ceil(k)
    return xs[f] if f == c else xs[f] + (xs[c] - xs[f]) * (k - f)

def rank(xs):
    order = sorted(range(len(xs)), key=lambda i: xs[i]); r = [0.0] * len(xs); i = 0
    while i < len(xs):
        j = i
        while j + 1 < len(xs) and xs[order[j + 1]] == xs[order[i]]: j += 1
        for k in range(i, j + 1): r[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return r

def spearman(a, b):
    ra, rb = rank(a), rank(b); ma, mb = st.mean(ra), st.mean(rb)
    num = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    den = math.sqrt(sum((x - ma) ** 2 for x in ra) * sum((y - mb) ** 2 for y in rb))
    return num / den if den else float('nan')

def load(fn, key, col):
    with open(os.path.join(NAT, fn)) as f:
        return {r[key]: float(r[col]) for r in csv.DictReader(f) if r.get(col) not in (None, '')}

def electrafi_native():
    err, idx = {}, {}
    with open(os.path.join(NAT, 'electrafi_hcd_full_epoch028_pred_cube_test1999_1gpu_conversion_summary.csv')) as f:
        for r in csv.DictReader(f):
            m = re.search(r'_([0-9.eE-]+)_test_(\d+)\.CHGCAR', r['chgcar'])
            if m: err[r['agm_id']] = float(m.group(1)); idx[r['agm_id']] = int(m.group(2))
    tinf = {}
    with open(os.path.join(NAT, 'electrafi_hcd_full_epoch028_test1999_1gpu_csv_logs_metrics.csv')) as f:
        bystep = {int(r['step']): float(r['Test Inference time (default)_step'])
                  for r in csv.DictReader(f) if r['Test Inference time (default)_step']}
    for k, i in idx.items():
        if i in bystep: tinf[k] = bystep[i]
    return err, tinf

E_EF, T_EF = electrafi_native()
T_C3 = {r['material_id']: float(r['gpu_time_s']) for r in csv.DictReader(open(os.path.join(RES, 'c3_inference_time.csv')))}
NATIVE = {  # case -> (per-crystal native error, reference error or None)
    'charge3net_tcd': (load('charge3net_tcd_direct_test1999_native_per_sample_nmae.csv', 'material_id', 'nmae'), 'rho0'),
    'charge3net_dcd': (load('charge3net_dcd_test1999_native_per_sample_nmae.csv', 'material_id', 'nmae'), 'rho0'),
    'edengnn_dcd': (load('edengnn_dcd_test1999_native_per_sample_nmae.csv', 'material_id', 'nmae'), 'rho0'),
    'electrafi_rho_direct': (E_EF, 'rho0'),
    'hamgnn_dm_direct': (load('hamgnn_dm_direct_step404999_test1999_native_per_sample_mae.csv', 'material_id', 'mae'), 'D0'),
    'hamgnn_dm_delta_updated': (load('hamgnn_dm_delta_last_test1999_native_per_sample_mae.csv', 'material_id', 'mae'), 'D0'),
    'hamgnn_h_direct': (load('hamgnn_h_direct_step364999_csr_graph_compare_full_per_sample.csv', 'material_id', 'ref_support_mae'), None),
    'deephe3_h_direct': (load('deephe3_h_direct_epoch027_csr_graph_compare_full_per_sample.csv', 'material_id', 'ref_support_mae'), None),
    'nextham_h_delta': (load('nextham_h_delta_latest_csr_graph_compare_full_per_sample.csv', 'material_id', 'ref_support_mae'), None),
}
REFS = {'rho0': load('one_step_charge_test1999_native_per_sample_nmae.csv', 'material_id', 'nmae'),
        'D0': load('one_step_dm_present_native_per_sample_mae.csv', 'material_id', 'mae')}

def main(path):
    rows = list(csv.DictReader(open(path)))
    cases = sorted({r['case'] for r in rows})
    out = []
    P = lambda *a: out.append(' '.join(str(x) for x in a))
    P('# E3: final-state agreement on strict converged pairs (initialized vs SAD)')
    P('case | n | med |dE| meV/atom | p99 | max | n>1meV/at | n>0.1meV/at | med |dgap| meV | n |dgap|>10meV | n |dEf|>10meV')
    for c in cases:
        d = []
        for r in rows:
            if r['case'] != c or r['model_converged'] != 'True' or r['reference_converged'] != 'True': continue
            if not (r['m_etot'] and r['r_etot'] and r['r_nat']): continue
            nat = int(r['r_nat'])
            dE = abs(float(r['m_etot']) - float(r['r_etot'])) / nat * 1000
            dg = abs(float(r['m_gap']) - float(r['r_gap'])) * 1000 if r['m_gap'] and r['r_gap'] else float('nan')
            df = abs(float(r['m_efermi']) - float(r['r_efermi'])) * 1000 if r['m_efermi'] and r['r_efermi'] else float('nan')
            d.append((dE, dg, df, r['material_id']))
        if not d: P(c, '| no data'); continue
        dEs = [x[0] for x in d]; dgs = [x[1] for x in d if not math.isnan(x[1])]; dfs = [x[2] for x in d if not math.isnan(x[2])]
        worst = max(d)
        P(f"{c} | {len(d)} | {st.median(dEs):.2e} | {q(dEs,.99):.2e} | {max(dEs):.2e} ({worst[3]}) | "
          f"{sum(x>1 for x in dEs)} | {sum(x>0.1 for x in dEs)} | {st.median(dgs):.2e} | {sum(x>10 for x in dgs)} | {sum(x>10 for x in dfs)}")

    P('\n# E2: per-crystal native error vs SCF outcome on strict pairs (Spearman)')
    P('case | n | rho_s(err, I_init/I_SAD) | rho_s(err, dI) | rho_s(err/ref, ratio) | frac beat ref | faster|beat ref | faster|not beat')
    for c in cases:
        if c not in NATIVE: continue
        err, refname = NATIVE[c]; ref = REFS.get(refname) if refname else None
        e, ratio, dI, rel, beat, fast = [], [], [], [], [], []
        for r in rows:
            if r['case'] != c or r['model_converged'] != 'True' or r['reference_converged'] != 'True': continue
            m = r['material_id']
            if m not in err or not r['model_loops'] or not r['reference_loops']: continue
            mi, ri = float(r['model_loops']), float(r['reference_loops'])
            e.append(err[m]); ratio.append(mi / ri); dI.append(ri - mi); fast.append(mi < ri)
            if ref and m in ref and ref[m] > 0:
                rel.append((err[m] / ref[m], mi / ri)); beat.append(err[m] < ref[m])
        line = f"{c} | {len(e)} | {spearman(e, ratio):+.3f} | {spearman(e, dI):+.3f}"
        if rel:
            fb = [f for f, b in zip([x[1] < 1 for x in rel], beat) if b]
            fn = [f for f, b in zip([x[1] < 1 for x in rel], beat) if not b]
            line += (f" | {spearman([x[0] for x in rel], [x[1] for x in rel]):+.3f} | {sum(beat)/len(beat):.3f}"
                     f" | {sum(fb)/max(1,len(fb)):.3f} (n={len(fb)}) | {sum(fn)/max(1,len(fn)):.3f} (n={len(fn)})")
        P(line)

    P('\n# E1: timing on strict pairs (seconds; SCF loop = sum of per-iteration GE times)')
    for c, tinf_of in (('charge3net_tcd', lambda m: T_C3.get(m)), ('charge3net_tcd[throughput-bound]', lambda m: C3_INF_S), ('electrafi_rho_direct', lambda m: T_EF.get(m))):
        tag = c; c = c.split('[')[0]
        tS, tM, tI, e2e = [], [], [], []
        for r in rows:
            if r['case'] != c or r['model_converged'] != 'True' or r['reference_converged'] != 'True': continue
            if not r['model_time_s'] or not r['reference_time_s']: continue
            ti = tinf_of(r['material_id'])
            if ti is None: continue
            a, b = float(r['reference_time_s']), float(r['model_time_s'])
            tS.append(a); tM.append(b); tI.append(ti); e2e.append(a / (b + ti))
        loop = [a / b for a, b in zip(tS, tM)]
        f = lambda xs: f"median {st.median(xs):.1f} [IQR {q(xs,.25):.1f}, {q(xs,.75):.1f}], p90 {q(xs,.9):.1f}"
        P(f"{tag}: n={len(tS)}")
        P('  T_SCF,SAD', f(tS)); P('  T_SCF,ML ', f(tM)); P('  T_inf    ', f(tI))
        P(f"  loop speedup median {st.median(loop):.3f}x; aggregate {sum(tS)/sum(tM):.3f}x")
        P(f"  end-to-end speedup (incl. inference) median {st.median(e2e):.3f}x; aggregate {sum(tS)/(sum(tM)+sum(tI)):.3f}x; "
          f"frac >1: {sum(x>1 for x in e2e)/len(e2e):.3f}; inference/T_SAD median {st.median([i/s for i,s in zip(tI,tS)]):.3f}")
        P(f"  end-to-end p10/p90 {q(e2e,.1):.3f}/{q(e2e,.9):.3f}; Spearman(T_inf, T_SAD) {spearman(tI, tS):+.3f}")
        P(f"  saved time per crystal median {st.median([s-m-i for s,m,i in zip(tS,tM,tI)]):.1f} s")
    print('\n'.join(out))

if __name__ == '__main__':
    main(sys.argv[1])
