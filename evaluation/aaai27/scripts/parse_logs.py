#!/usr/bin/env python3
"""Parse closed-loop ABACUS logs: final energy, gap, Fermi level, first-step drho, atom count."""
import csv, os, re, sys

TAIL = 400_000
HEAD = 32_000
re_final = re.compile(r'!FINAL_ETOT_IS\s+(\S+)\s+eV')
re_gap = re.compile(r'E_gap\(k\)\s+\S+\s+(\S+)')
re_ef = re.compile(r'E_Fermi\s+\S+\s+(\S+)')
re_nat = re.compile(r'TOTAL ATOM NUMBER\s*=\s*(\d+)')
re_drho = re.compile(r'Electron density deviation\s+(\S+)')
re_nelec = re.compile(r'(?:AUTOSET number of electrons|total electron number|number of electrons)\D*?([\d.]+)', re.I)

def parse(path):
    path = path.strip()
    out = dict(etot='', gap='', efermi='', nat='', drho1='', nelec='', conv='')
    try:
        size = os.path.getsize(path)
        with open(path, 'rb') as f:
            head = f.read(HEAD).decode('utf-8', 'replace')
            f.seek(max(0, size - TAIL))
            tail = f.read().decode('utf-8', 'replace')
    except OSError:
        return out
    m = re_nat.search(head); out['nat'] = m.group(1) if m else ''
    m = re_nelec.search(head); out['nelec'] = m.group(1) if m else ''
    m = re_final.findall(tail); out['etot'] = m[-1] if m else ''
    m = re_gap.findall(tail); out['gap'] = m[-1] if m else ''
    m = re_ef.findall(tail); out['efermi'] = m[-1] if m else ''
    text = tail if size <= TAIL else None
    if text is None:
        with open(path, 'rb') as f:
            text = f.read().decode('utf-8', 'replace')
    m = re_drho.search(text[text.find('#ELEC ITER#'):] if '#ELEC ITER#' in text else '')
    out['drho1'] = m.group(1) if m else ''
    out['conv'] = str('#SCF IS CONVERGED#' in tail)
    return out

def work(args):
    row, fields = args
    mp = parse(row['model_log'])
    rec = {k: row[k].strip() for k in fields}
    rec.update({'m_' + k: v for k, v in mp.items()})
    return rec, row['reference_log'].strip()

def main(inputs, outpath):
    from multiprocessing import Pool
    fields = ['case', 'material_id', 'model_loops', 'reference_loops', 'model_converged',
              'reference_converged', 'model_time_s', 'reference_time_s']
    rows = []
    for inp in inputs:
        with open(inp, newline='') as fi:
            rows.extend(csv.DictReader(fi))
    refs = sorted({r['reference_log'].strip() for r in rows})
    with Pool(16) as pool:
        ref_parsed = dict(zip(refs, pool.map(parse, refs, chunksize=8)))
        print('refs', len(refs), flush=True)
        recs = pool.map(work, [(r, fields) for r in rows], chunksize=8)
    with open(outpath, 'w', newline='') as fo:
        w = None
        for rec, rl in recs:
            rec.update({'r_' + k: v for k, v in ref_parsed[rl].items()})
            if w is None:
                w = csv.DictWriter(fo, fieldnames=list(rec)); w.writeheader()
            w.writerow(rec)
    print('rows', len(recs), flush=True)

if __name__ == '__main__':
    main(sys.argv[2:], sys.argv[1])
