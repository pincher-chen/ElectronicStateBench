#!/usr/bin/env python3
"""Add INIT SCF time, first-step density deviation, gap and Fermi level to a learned-rho cube campaign.

    python collect_learned_rho_cube.py RAW_SCF_CSV ARM OUT_CSV   (ARM "-" keeps every row)

RAW_SCF_CSV is the campaign's reconciled raw_scf.csv (one selected run per crystal, with the paths and
SHA256 of its ABACUS stdout and running_scf.log). Each log is checked against its recorded SHA256 before
use. From the stdout (running.log): the GE iterations (count, summed TIME/s, first DRHO) and the INIT SCF
time; from running_scf.log via parse_logs.parse: convergence, final energy, gap, Fermi level, atom count.
The iteration count and loop time must match the raw CSV.
"""
import csv, hashlib, os, re, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from parse_logs import parse

raw, arm, out = sys.argv[1:4]
ge = re.compile(r'^\s*GE(\d+)\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+)\s*$')
init = re.compile(r'DONE\(\s*([0-9.eE+-]+)\s+SEC\)\s*:\s*INIT SCF')
sha = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest()
rows = []
for r in csv.DictReader(open(raw)):
    if arm != '-' and r['arm'] != arm:
        continue
    so, lg = r['model_stdout'], r['model_log']
    rec = dict(material_id=r['material_id'], converged=False, loops='', time_s='', init_s='', etot_ev='', gap_ev='',
               efermi_ev='', nat='', drho1='')
    if r['model_converged'] == 'True':
        assert sha(so) == r['model_stdout_sha256'] and sha(lg) == r['model_log_sha256'], r['material_id']
        its, t_init = [], ''
        for l in open(so, errors='replace'):
            g = ge.match(l)
            if g: its.append((int(g.group(1)), float(g.group(5)), g.group(4)))
            i = init.search(l)
            if i: t_init = i.group(1)
        p = parse(lg)
        assert [k for k, *_ in its] == list(range(1, len(its) + 1)) and p['conv'] == 'True' and t_init, r['material_id']
        assert len(its) == int(r['model_iterations']), r['material_id']
        assert abs(sum(t for _, t, _ in its) - float(r['model_loop_time_s'])) < 0.05, r['material_id']
        rec.update(converged=True, loops=len(its), time_s=round(sum(t for _, t, _ in its), 4), init_s=t_init,
                   etot_ev=p['etot'], gap_ev=p['gap'], efermi_ev=p['efermi'], nat=p['nat'], drho1=its[0][2])
    rows.append(rec)
with open(out, 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n'); w.writeheader(); w.writerows(rows)
print(f'{arm}: {len(rows)} cases, {sum(r["converged"] for r in rows)} converged')
