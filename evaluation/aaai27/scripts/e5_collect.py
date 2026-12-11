#!/usr/bin/env python3
"""E5: collect interpolated-oracle SCF runs (run on the CPU cluster; pure Python)."""
import csv, glob, os, re, sys
# Usage: python e5_collect.py <out.csv> <ESB_WORK_ROOT>/scf_init_benchmark_1999/e5_interp
ROOT = sys.argv[2]
re_ge = re.compile(r'^\s*GE(\d+)\s+\S+\s+\S+\s+\S+\s+(\S+)', re.M)
re_final = re.compile(r'!FINAL_ETOT_IS\s+(\S+)\s+eV')
out = []
for d in sorted(glob.glob(ROOT + '/e5_*/e5_*__agm*')):
    case, mid = os.path.basename(d).split('__')
    rec = dict(case=case, material_id=mid, loops='', converged=False, time_s='', etot='', status='missing')
    logs = glob.glob(d + '/OUT.*/running_scf.log')
    if logs:
        t = open(logs[0], errors='replace').read()
        rec['converged'] = '#SCF IS CONVERGED#' in t
        rec['loops'] = len(re.findall(r'#ELEC ITER#', t)) // 1 or ''
        m = re_final.findall(t); rec['etot'] = m[-1] if m else ''
        rec['status'] = 'done'
    if os.path.exists(d + '/running.log'):
        ge = re_ge.findall(open(d + '/running.log', errors='replace').read())
        if ge:
            rec['time_s'] = sum(float(x[1]) for x in ge)
            rec['loops'] = max(int(x[0]) for x in ge)
    out.append(rec)
w = csv.DictWriter(open(sys.argv[1], 'w', newline=''), fieldnames=list(out[0])); w.writeheader(); [w.writerow(r) for r in out]
print('rows', len(out), 'done', sum(r['status'] == 'done' for r in out), 'converged', sum(r['converged'] for r in out))
