#!/usr/bin/env python3
"""Collect the cube-only exact-density (oracle rho) restart campaign into the final_state_all.csv layout.

The camera-ready oracle-rho row replaces the original binary CHARGE-DENSITY.restart injection, which did
not reproduce the converged density exactly (first-step DRHO ~1e-5, median 3 iterations), with a
real-space chg.cube injection of the same converged density (init_chg file, read_file_dir ./INIT).
ABACUS build, physical INPUT, STRU, KPT and MPI layout match the benchmark; only output dumps differ.

    python3 collect_oracle_rho_cube.py CAMPAIGN_DIR OUT_CSV

Per case: status/convergence from result.txt, every GE iteration from abacus.stdout, the INIT SCF time,
and final energy/gap/Fermi level/atom count from running_scf.log via parse_logs.parse (same parser as
every other benchmark row; parse_logs.py must sit next to this script). A case without result.txt or without an explicit cube read counts as not converged.
"""
import csv, glob, os, re, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from parse_logs import parse

camp, out = sys.argv[1], sys.argv[2]
ge = re.compile(r'^\s*GE(\d+)\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+)\s*$')
init = re.compile(r'DONE\(\s*([0-9.eE+-]+)\s+SEC\)\s*:\s*INIT SCF')
ids = [r['material_id'] for r in csv.DictReader(open(os.path.join(camp, 'tasks.tsv')), delimiter='\t')]
assert len(ids) == len(set(ids)), 'duplicate ids in tasks.tsv'
rows = []
for m in ids:
    d = os.path.join(camp, 'cases', m)
    res = {}
    if os.path.exists(os.path.join(d, 'result.txt')):
        res = dict(l.strip().split('=', 1) for l in open(os.path.join(d, 'result.txt')) if '=' in l)
    its, t_init = [], ''
    so = os.path.join(d, 'abacus.stdout')
    if os.path.exists(so):
        for l in open(so, errors='replace'):
            g = ge.match(l)
            if g: its.append((int(g.group(1)), float(g.group(2)), float(g.group(4)), float(g.group(5))))
            i = init.search(l)
            if i: t_init = i.group(1)
    lg = glob.glob(os.path.join(d, 'OUT.*', 'running_scf.log'))
    p = parse(lg[0]) if len(lg) == 1 else {}
    ok = (res.get('status') == 'success' and res.get('scf_converged') == '1' and res.get('cube_read_verified') == '1'
          and res.get('abacus_exit') == '0' and len(its) > 0 and [k for k, *_ in its] == list(range(1, len(its) + 1)))
    if ok:
        assert int(res['iterations']) == len(its), (m, res['iterations'], len(its))
        assert p.get('conv') == 'True' and p.get('etot'), (m, p)
        assert abs(float(p['etot']) - its[-1][1]) < 1e-3, (m, p['etot'], its[-1][1])
    rows.append(dict(material_id=m, converged=ok, loops=len(its) if its else '', time_s=sum(t for *_, t in its) if its else '',
                     init_s=t_init, etot_ev=p.get('etot', ''), gap_ev=p.get('gap', ''), efermi_ev=p.get('efermi', ''),
                     nat=p.get('nat', ''), drho1=its[0][2] if its else '',
                     slurm_job_id=res.get('slurm_job_id', '')))
with open(out, 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n'); w.writeheader(); w.writerows(rows)
print(f'{len(rows)} cases, {sum(r["converged"] for r in rows)} converged, '
      f'loops={sorted({r["loops"] for r in rows if r["converged"]})}, max drho1={max(r["drho1"] for r in rows if r["converged"]):.3e}')
