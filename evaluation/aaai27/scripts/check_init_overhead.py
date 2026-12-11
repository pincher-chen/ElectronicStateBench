#!/usr/bin/env python3
"""CHECK: time spent in ABACUS 'INIT SCF' (after POTENTIALS) per run; excluded from the GE-sum T."""
import csv, os, re, sys
from multiprocessing import Pool
re_pot = re.compile(r'DONE\(\s*([\d.]+)\s*SEC\)\s*:\s*POTENTIALS')
re_init = re.compile(r'DONE\(\s*([\d.]+)\s*SEC\)\s*:\s*INIT SCF')

def init_time(log):
    run = os.path.join(os.path.dirname(os.path.dirname(log.strip())), 'running.log')
    try:
        t = open(run, errors='replace').read(200000)
    except OSError:
        return ''
    a, b = re_pot.search(t), re_init.search(t)
    return f'{float(b.group(1)) - float(a.group(1)):.3f}' if a and b else ''

rows = []
for f in sys.argv[2:]:
    rows += list(csv.DictReader(open(f)))
with Pool(16) as p:
    mi = p.map(init_time, [r['model_log'] for r in rows], chunksize=16)
    refs = sorted({r['reference_log'].strip() for r in rows}); ri = dict(zip(refs, p.map(init_time, refs, chunksize=16)))
with open(sys.argv[1], 'w', newline='') as fo:
    w = csv.writer(fo); w.writerow(['case', 'material_id', 'model_init_s', 'reference_init_s'])
    for r, m in zip(rows, mi):
        w.writerow([r['case'], r['material_id'], m, ri[r['reference_log'].strip()]])
print('rows', len(rows))
