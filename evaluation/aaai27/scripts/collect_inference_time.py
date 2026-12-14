#!/usr/bin/env python3
"""inference_time_camera_ready.csv: per-structure GPU inference time of every learned initializer in Table 3.

    cd evaluation/aaai27/results
    python ../scripts/collect_inference_time.py c3_inference_time.csv EDEN_TEST_SET_TIME C3R_TEST_SET_TIME PILOT80 RETIME140 MATRIX_CSV \\
        inference_time_camera_ready.csv

Each time is the record of the inference run that produced the injected prediction (4 x H100, batch 1, 2,500 probes per
forward batch; Trainer `time` = data loading incl. probe-graph construction + forward, summed over probe chunks):
  charge3net_tcd        direct Charge3Net-E3, step 99,935: c3_inference_time.csv (the review-version record)
  edengnn_dcd           EdenGNN residual, step 297,420: test_set_time.csv of its cube-export inference run
  charge3net_dcd        Charge3Net-E3 residual, step 300,000: the direct model's record (same architecture, same probe
                        grid). Its own cube-export run (inference_records/charge3net_dcd_test_set_time.csv) was 2.9x
                        slower than the direct record, while the direct model on that allocation was ~1.05x
                        (charge3net_tcd_pilot80_same_allocation_test_set_time.csv) and a re-timing of the residual model
                        on 140 crystals (charge3net_dcd_retime140.csv, time_density.py) reproduces the direct record;
                        the three ratios are printed.
  electrafi_rho_direct  ELECTRAFI, epoch 28: native/electrafi_*_csv_logs_metrics.csv (read through analyze.py)
  D/H rows              inference_records/matrix_inference_time.csv (collect_matrix_inference_time.py): model input to
                        the written CSR file
"""
import csv, os, statistics as st, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze import T_EF

c3d, eden, c3r, pilot, retime, mat, out = sys.argv[1:8]
T = {'electrafi_rho_direct': {m: float(t) for m, t in T_EF.items()},
     'charge3net_tcd': {r['material_id']: float(r['gpu_time_s']) for r in csv.DictReader(open(c3d))}}
rec = lambda p: {r['filename'][:-len('.pkl')]: float(r['time']) for r in csv.DictReader(open(p))}
T['edengnn_dcd'] = rec(eden)
own = rec(c3r)
assert len(T['edengnn_dcd']) == len(own) == 1992 and set(own) <= set(T['charge3net_tcd'])
T['charge3net_dcd'] = {m: T['charge3net_tcd'][m] for m in own}


def ratio(num, label):
    r = sorted(v / T['charge3net_tcd'][m] for m, v in num.items())
    print(f'{label}: n={len(r)}, median {st.median(r):.3f}, IQR {r[len(r) // 4]:.3f}-{r[3 * len(r) // 4]:.3f}')


ratio(own, 'residual Charge3Net-E3 own export run / direct record')
ratio(rec(pilot), 'direct Charge3Net-E3 on the same allocation (80 crystals) / direct record')
ratio({r['material_id']: float(r['gpu_time_s']) for r in csv.DictReader(open(retime))}, 'residual Charge3Net-E3 re-timed (140 crystals) / direct record')
for r in csv.DictReader(open(mat)):
    T.setdefault(r['case'], {})[r['material_id']] = float(r['gpu_time_s'])
with open(out, 'w', newline='') as f:
    w = csv.writer(f, lineterminator='\n'); w.writerow(['case', 'material_id', 'gpu_time_s'])
    for case in sorted(T):
        for m in sorted(T[case]): w.writerow([case, m, repr(T[case][m])])
print('; '.join(f'{c}: {len(v)}' for c, v in sorted(T.items())))
