#!/usr/bin/env python3
"""inference_time_camera_ready.csv: per-structure GPU inference time of every learned rho initializer in Table 3.

    cd evaluation/aaai27/results
    python ../scripts/collect_inference_time.py c3_inference_time.csv EDEN_TEST_SET_TIME C3R_TEST_SET_TIME inference_time_camera_ready.csv

Each time is the record of the inference run that produced the injected prediction (4 x H100, batch 1, 2,500 probes per
forward batch; Trainer `time` = data loading incl. probe-graph construction + forward, summed over probe chunks):
  charge3net_tcd        direct Charge3Net-E3, step 99,935: c3_inference_time.csv (the review-version record)
  edengnn_dcd           EdenGNN residual, step 297,420: test_set_time.csv of its cube-export inference run
  charge3net_dcd        Charge3Net-E3 residual, step 300,000: test_set_time.csv of its cube-export inference run
  electrafi_rho_direct  ELECTRAFI, epoch 28: native/electrafi_*_csv_logs_metrics.csv (read through analyze.py)
"""
import csv, os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze import T_EF

c3d, eden, c3r, out = sys.argv[1:5]
T = {'electrafi_rho_direct': {m: float(t) for m, t in T_EF.items()},
     'charge3net_tcd': {r['material_id']: float(r['gpu_time_s']) for r in csv.DictReader(open(c3d))}}
for case, p in (('edengnn_dcd', eden), ('charge3net_dcd', c3r)):
    T[case] = {r['filename'][:-len('.pkl')]: float(r['time']) for r in csv.DictReader(open(p))}
    assert len(T[case]) == 1992 and set(T[case]) <= set(T['charge3net_tcd']), case
with open(out, 'w', newline='') as f:
    w = csv.writer(f, lineterminator='\n'); w.writerow(['case', 'material_id', 'gpu_time_s'])
    for case in sorted(T):
        for m in sorted(T[case]): w.writerow([case, m, repr(T[case][m])])
print('; '.join(f'{c}: {len(v)}' for c, v in sorted(T.items())))
