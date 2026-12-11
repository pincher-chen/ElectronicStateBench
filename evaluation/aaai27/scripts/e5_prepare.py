#!/usr/bin/env python3
"""E5: build interpolated initial states s_a = s* + a (s_hat - s*) and ABACUS case directories.

rho: interpolate rho(G) of the restart files (oracle G-sphere mapped onto the learned full FFT box by Miller index).
D/H: interpolate real-space CSR entrywise on the union sparsity pattern.
"""
import csv, os, random, re, sys
import numpy as np

# Root of the closed-loop work tree (see e4_matrix_metrics.py) and the per-case ABACUS runner script.
W = os.environ['ESB_WORK_ROOT']
BENCH = W + '/scf_init_benchmark_1999'
OUT = BENCH + '/e5_interp'
RUNNER = os.environ.get('ESB_CASE_RUNNER', W + '/run_scf_init_case.sh')
SOURCES = {  # tag: (learned case, oracle case, init file name, init_chg)
    'rho': ('charge3net_tcd', 'oracle_density', 'Scf-Spinoff-H-CHARGE-DENSITY.restart', 'file'),
    'dm': ('hamgnn_dm_direct', 'oracle_dm', 'dmrs1_nao.csr', 'dm'),
    'h': ('hamgnn_h_direct', 'oracle_h', 'hrs1_nao.csr', 'hr'),
}
ALPHAS = [0.1, 0.25, 0.5]


# ---------- restart (rho(G)) ----------
def read_records(path):
    b = open(path, 'rb').read(); i = 0; recs = []
    while i < len(b):
        n = int(np.frombuffer(b, np.int32, 1, i)[0]); i += 4
        for sz in (4, 8, 16):
            j = i + n * sz
            if j + 4 <= len(b) and int(np.frombuffer(b, np.int32, 1, j)[0]) == n:
                recs.append(b[i:j]); i = j + 4; break
        else:
            raise ValueError(f'{path}: bad record at {i}')
    return recs


def write_records(path, recs):
    with open(path, 'wb') as f:
        for raw, sz in recs:
            n = len(raw) // sz
            f.write(np.int32(n).tobytes()); f.write(raw); f.write(np.int32(n).tobytes())


def interp_restart(f_star, f_hat, alphas, outs):
    rs, rh = read_records(f_star), read_records(f_hat)
    ms = np.frombuffer(rs[2], np.int32).reshape(-1, 3); gs = np.frombuffer(rs[3], np.complex128)
    mh = np.frombuffer(rh[2], np.int32).reshape(-1, 3); gh = np.frombuffer(rh[3], np.complex128)
    key = lambda m: (m[:, 0].astype(np.int64) * 4096 + m[:, 1]) * 4096 + m[:, 2]
    idx = {k: i for i, k in enumerate(key(mh))}
    pos = np.array([idx.get(k, -1) for k in key(ms)])
    if (pos < 0).any():
        raise ValueError(f'{(pos < 0).sum()} oracle G vectors missing from learned box')
    g_star = np.zeros_like(gh); g_star[pos] = gs
    g0 = idx[0]
    rel_g0 = abs(g_star[g0] - gh[g0]) / abs(g_star[g0])
    rel_common = np.linalg.norm(gh[pos] - gs) / np.linalg.norm(gs)
    if rel_g0 > 1e-3 or rel_common > 0.2:
        raise ValueError(f'convention check failed: G0 rel {rel_g0:.2e}, common rel {rel_common:.2e}')
    for a, out in zip(alphas, outs):
        g = g_star + a * (gh - g_star)
        write_records(out, [(rh[0], 4), (rh[1], 8), (rh[2], 4), (g.astype(np.complex128).tobytes(), 16)])
    return dict(rel_g0=rel_g0, rel_common=rel_common)


# ---------- CSR (D/H) ----------
def read_csr(path):
    text = open(path).read()
    head, body = text.split('row pointers.', 1)
    n = int(re.search(r'(\d+)\s*#\s*number of localized basis', head).group(1))
    chunks = body.split('# CSR values')
    hdr = re.sub(r'#[^\n]*', ' ', chunks[0]).split()[-4:]
    import scipy.sparse as sp
    mats = {}
    for ch in chunks[1:]:
        vpart, rest = ch.split('# CSR column indices'); cpart, ppart = rest.split('# CSR row pointers')
        ptok = ppart.split(); R = tuple(int(x) for x in hdr[:3])
        ptr = np.array(ptok[:n + 1], np.int64); hdr = ptok[n + 1:n + 5]
        vals = np.array(vpart.split(), float); cols = np.array(cpart.split(), np.int64)
        if len(vals) != ptr[-1]:
            raise ValueError(f'{path}: nnz mismatch at R={R}')
        mats[R] = mats.get(R, 0) + sp.csr_matrix((vals, cols, ptr), shape=(n, n))
    i = text.index('row pointers.'); j = text.index('\n', text.index('#---', i)) + 1
    return n, mats, text[:j], None


def write_csr(path, n, mats, header):
    Rs = sorted(mats)
    header = re.sub(r'(\n\s*)\d+(\s*#\s*number of Bravais lattice vector R)', rf'\g<1>{len(Rs)}\g<2>', header, count=1)
    with open(path, 'w') as f:
        f.write(header + '\n')
        for R in Rs:
            m = mats[R].tocsr(); m.sort_indices()
            f.write(f' {R[0]} {R[1]} {R[2]} {m.nnz}\n')
            if m.nnz == 0:
                continue
            f.write(' # CSR values\n'); _rows(f, [f'{v:.8e}' for v in m.data])
            f.write(' # CSR column indices\n'); _rows(f, [str(c) for c in m.indices])
            f.write(' # CSR row pointers\n'); _rows(f, [str(p) for p in m.indptr])
            f.write('\n')


def _rows(f, items, k=16):
    for s in range(0, len(items), k):
        f.write(' ' + ' '.join(items[s:s + k]) + '\n')


def interp_csr(f_star, f_hat, alphas, outs):
    n1, Ms, header, _ = read_csr(f_star)
    n2, Mh, _, _ = read_csr(f_hat)
    assert n1 == n2
    import scipy.sparse as sp
    Rs = set(Ms) | set(Mh)
    zero = sp.csr_matrix((n1, n1))
    num = den = 0.0
    for R in Rs:
        d = Mh.get(R, zero) - Ms.get(R, zero); num += abs(d).sum(); den += abs(Ms.get(R, zero)).sum()
    for a, out in zip(alphas, outs):
        mats = {R: (Ms.get(R, zero) + a * (Mh.get(R, zero) - Ms.get(R, zero))).tocsr() for R in Rs}
        for m in mats.values():
            m.eliminate_zeros()
        write_csr(out, n1, mats, header)
    # sanity: re-read the alpha=0 equivalent is not written; check round trip of first output
    n3, Mr, _, _ = read_csr(outs[0])
    a = alphas[0]
    err = max(abs(Mr.get(R, zero) - (Ms.get(R, zero) + a * (Mh.get(R, zero) - Ms.get(R, zero)))).max() for R in Rs)
    if err > 1e-6 * max(abs(m).max() for m in Ms.values()):
        raise ValueError(f'round-trip error {err:.2e}')
    return dict(rel_l1=num / den, roundtrip=err)


# ---------- case directories ----------
def make_case(tag, a, mid):
    learned, oracle, fname, init_chg = SOURCES[tag]
    case = f'e5_{tag}_a{int(round(a * 100)):03d}'
    src = f'{BENCH}/{learned}/{learned}__{mid}'
    d = f'{OUT}/{case}/{case}__{mid}'
    os.makedirs(d + '/INIT', exist_ok=True)
    for ln in ('KPT', 'STRU', 'structure.mcif'):
        tgt = os.path.realpath(f'{src}/{ln}')
        if not os.path.lexists(f'{d}/{ln}'):
            os.symlink(tgt, f'{d}/{ln}')
    env = dict(l.strip().split('=', 1) for l in open(f'{src}/.case.env') if '=' in l)
    inp = open(f'{src}/INPUT').read()
    inp = re.sub(r'(?m)^(suffix\s+)\S+', rf'\g<1>SCFInit_{case}', inp)
    inp = re.sub(r'(?m)^(init_chg\s+)\S+', rf'\g<1>{init_chg}', inp)
    if fname.endswith('.restart'):
        fname = f'SCFInit_{case}-CHARGE-DENSITY.restart'
    open(f'{d}/INPUT', 'w').write(inp)
    with open(f'{d}/.case.env', 'w') as f:
        f.write(f"CASE_NAME={case}\nMATERIAL_ID={mid}\nOUTPUT_DIR=OUT.SCFInit_{case}\n"
                f"NNODES={env.get('NNODES', '1')}\nNPROC={env.get('NPROC', '32')}\n")
    sh = f'{d}/{case}__{mid}_single.sh'
    with open(sh, 'w') as f:
        f.write(f"#!/usr/bin/env bash\n# Resources: {env.get('NNODES', '1')} node(s), {env.get('NPROC', '32')} processes, OMP=1\n"
                f"exec {RUNNER}\n")
    os.chmod(sh, 0o755)
    return f'{d}/INIT/{fname}'


def init_path(case, mid, fname):
    import glob
    hits = glob.glob(f'{BENCH}/{case}/{case}__{mid}/INIT/*')
    assert len(hits) == 1, hits
    return os.path.realpath(hits[0])


def prepare_one(mid):
    rows = []
    for tag, (learned, oracle, fname, _) in SOURCES.items():
        try:
            outs = [make_case(tag, a, mid) for a in ALPHAS]
            f_star = init_path(oracle, mid, fname); f_hat = init_path(learned, mid, fname)
            info = (interp_restart if tag == 'rho' else interp_csr)(f_star, f_hat, ALPHAS, outs)
            rows.append(dict(material_id=mid, tag=tag, ok=True, **{k: f'{v:.3e}' for k, v in info.items()}))
        except Exception as e:  # noqa: BLE001
            rows.append(dict(material_id=mid, tag=tag, ok=False, error=repr(e)[:200]))
    return rows


def main():
    from multiprocessing import Pool
    ids = [l.strip() for l in open(sys.argv[1]) if l.strip()]
    nproc = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    with Pool(nproc) as pool:
        rows = [r for rs in pool.imap_unordered(prepare_one, ids) for r in rs]
    with open(sys.argv[2], 'w', newline='') as f:
        keys = sorted({k for r in rows for k in r})
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); [w.writerow(r) for r in rows]
    print('ok', sum(r['ok'] is True for r in rows), 'of', len(rows))


if __name__ == '__main__':
    main()
