"""Collect per-structure Charge3Net-E3 (direct) inference times from the frozen test run records."""
import csv, glob, sys
import torch

main_dir, missing_csv, out = sys.argv[1], sys.argv[2], sys.argv[3]
chunks = {}
for f in glob.glob(main_dir + '/*.pt'):
    d = torch.load(f, map_location='cpu')
    name = d['filename'].replace('.cube', '')
    chunks.setdefault(name, {})[d['probe_offset']] = (float(d['time']), int(d['num_probes']),
                                                      d['grid_shape'])
rows = {}
for name, offs in chunks.items():
    gs = next(iter(offs.values()))[2]
    total = gs[0] * gs[1] * gs[2]
    got = sum(v[1] for v in offs.values())
    rows[name] = dict(material_id=name, gpu_time_s=sum(v[0] for v in offs.values()),
                      probes=got, grid=total, complete=got >= total, source='main')
with open(missing_csv) as f:
    rd = csv.DictReader(f)
    print('missing71 header', rd.fieldnames)
    for r in rd:
        name = r[rd.fieldnames[0]].replace('.cube', '')
        if name in rows and rows[name]['complete']:
            continue
        rows[name] = dict(material_id=name, gpu_time_s=float(r[rd.fieldnames[1]]), probes='', grid='',
                          complete=True, source='missing71')
with open(out, 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=['material_id', 'gpu_time_s', 'probes', 'grid', 'complete', 'source'])
    w.writeheader(); [w.writerow(v) for v in rows.values()]
print('structures', len(rows), 'complete', sum(bool(v['complete']) for v in rows.values()))
