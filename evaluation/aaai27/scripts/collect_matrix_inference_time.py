#!/usr/bin/env python3
"""inference_records/matrix_inference_time.csv: per-structure inference time of the five learned D/H initializers.

    python collect_matrix_inference_time.py INFERENCE_ROOT OUT_CSV

INFERENCE_ROOT is the inference work tree (manifests/, outputs/, logs/). The time runs from the model input to the
written CSR file the solver reads (dmrs1_nao.csr or hrs1_nao.csr); graph inputs precomputed from the structure are not
counted.
  deephe3_h_direct: recorded per-structure total_seconds (graph build, forward, HDF5 write) plus the CSR export seconds.
  hamgnn_*, nextham_h_delta: no per-structure record; the interval between consecutive CSR files written by the same
      sequential inference worker (worker order from its ids file; file mtimes, one-second resolution). A worker's first
      structure, which also absorbs model loading, takes that worker's median interval. On DeepH-E3 the same interval
      matches the recorded time to a median ratio of 1.000 (IQR 0.986-1.015); the check is printed.
  NextHAM's two crystals predicted in a separate recovery run take the run's median interval.
"""
import csv, os, statistics as st, sys

root, out = sys.argv[1:3]
os.chdir(root)


def ids_of(sp):
    return [[l.strip() for l in open(f'manifests/{sp}/{f}') if l.strip()] for f in sorted(os.listdir(f'manifests/{sp}'))]


def gaps(sp, out_dir, fn):
    res = {}
    for ids in ids_of(sp):
        have = [(m, os.path.getmtime(f'outputs/{out_dir}/{m}/{fn}')) for m in ids if os.path.exists(f'outputs/{out_dir}/{m}/{fn}')]
        g = {b: tb - ta for (a, ta), (b, tb) in zip(have, have[1:]) if tb >= ta}
        med = st.median(g.values())
        for m, _ in have:
            res.setdefault(m, (g[m], 'output_interval') if m in g else (med, 'worker_median'))
    return res


T = {'hamgnn_dm_direct': gaps('splits_hamgnn_dm_direct_2', 'hamgnn_dm_direct_step404999_test1999', 'dmrs1_nao.csr'),
     'hamgnn_dm_delta_updated': gaps('splits_hamgnn_dm_delta_last_4', 'hamgnn_dm_delta_last_test1999', 'dmrs1_nao.csr'),
     'hamgnn_h_direct': gaps('splits_hamgnn_h_direct_1', 'hamgnn_h_direct_step364999_test1999', 'hrs1_nao.csr'),
     'nextham_h_delta': gaps('splits_nextham_h_delta_latest_present_2jobs', 'nextham_h_delta_latest_test1999', 'hrs1_nao.csr')}
allids = [m for ids in ids_of('splits_hamgnn_h_direct_1') for m in ids]
med = st.median(v for v, _ in T['nextham_h_delta'].values())
for m in allids:
    if m not in T['nextham_h_delta'] and os.path.exists(f'outputs/nextham_h_delta_latest_test1999/{m}/hrs1_nao.csr'):
        T['nextham_h_delta'][m] = (med, 'run_median_recovered')
L = 'logs/deephe3_h_direct_epoch027_test1999'
inf = {r['material_id']: float(r['total_seconds']) for w in ('00', '01')
       for r in csv.DictReader(open(f'{L}/inference_worker{w}.csv')) if r['status'] == 'ok'}
exp = {}
for p in [f'{L}/export_worker00.csv', f'{L}/export_worker01.csv', 'logs/deephe3_h_direct_epoch027_csr_resume/export_resume_worker00.csv',
          'logs/deephe3_h_direct_epoch027_csr_resume/export_resume_worker01.csv']:
    for r in csv.DictReader(open(p)):
        if r['status'] == 'ok': exp[r['material_id']] = float(r['seconds'])
T['deephe3_h_direct'] = {m: (inf[m] + exp[m], 'recorded_total_plus_export') for m in inf if m in exp}
# validation: HDF5-file interval of the DeepH-E3 workers vs their recorded total_seconds
r = []
for ids in ids_of('splits_deephe3_h_direct_epoch027_test1999_2'):
    t = [max(os.path.getmtime(os.path.join(f'outputs/deephe3_h_direct_epoch027_test1999_h5/{m}', x))
             for x in os.listdir(f'outputs/deephe3_h_direct_epoch027_test1999_h5/{m}')) for m in ids]
    r += [(t[i] - t[i - 1]) / inf[ids[i]] for i in range(1, len(ids))]
r.sort()
print(f'DeepH-E3 check: file interval / recorded time, n={len(r)}, median {st.median(r):.3f}, IQR {r[len(r) // 4]:.3f}-{r[3 * len(r) // 4]:.3f}')
with open(out, 'w', newline='') as f:
    w = csv.writer(f, lineterminator='\n'); w.writerow(['case', 'material_id', 'gpu_time_s', 'source'])
    for c in sorted(T):
        for m in sorted(T[c]): w.writerow([c, m, f'{T[c][m][0]:.3f}', T[c][m][1]])
for c in sorted(T):
    print(f'{c}: {len(T[c])} crystals, median {st.median(v for v, _ in T[c].values()):.1f} s')
