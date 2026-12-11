#!/usr/bin/env python3
"""E4: physically constrained errors of learned D/H initializers (Gamma point + full-k electron count).

For each crystal: read S (npz) and the converged D*, H* (oracle CSR); for each learned initializer read
its injected CSR. Metrics (Gamma: M(G) = sum_R M^R; A = S^1/2 D S^1/2 / 2 in the orthonormal basis):
  D: ne_err (full-k, sum_R <D^R,S^R>), idem (||A^2-A||/||A||), subspace distance, orthonormal Frobenius error
  H: subspace distance of the occupied generalized eigenvectors, shift-removed occupied-eigenvalue MAE (eV)
"""
import csv, os, re, sys, time
import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp

RY = 13.605693122994
# Root of the closed-loop work tree: holds test_2k+_res/<id>/ (SAD runs with npz exports)
# and scf_init_benchmark_1999/ (per-initializer case directories and _oracle_csr/).
B = os.environ['ESB_WORK_ROOT']
BENCH = B + '/scf_init_benchmark_1999'
D_CASES = ['hamgnn_dm_direct', 'hamgnn_dm_delta_updated']
H_CASES = ['hamgnn_h_direct', 'deephe3_h_direct', 'nextham_h_delta']


def read_csr(path):
    """ABACUS real-space CSR -> (N, {R: scipy csr}); parsed between the section labels."""
    with open(path) as f:
        text = f.read()
    head, body = text.split('row pointers.', 1)
    n = int(re.search(r'(\d+)\s*#\s*number of localized basis', head).group(1))
    chunks = body.split('# CSR values')
    hdr = re.sub(r'#[^\n]*', ' ', chunks[0]).split()[-4:]
    mats = {}
    for ch in chunks[1:]:
        vpart, rest = ch.split('# CSR column indices')
        cpart, ppart = rest.split('# CSR row pointers')
        ptok = ppart.split()
        R = tuple(int(x) for x in hdr[:3])
        ptr = np.array(ptok[:n + 1], np.int64)
        hdr = ptok[n + 1:n + 5]  # header of the next block
        vals = np.array(vpart.split(), float); cols = np.array(cpart.split(), np.int64)
        nnz = int(ptr[-1])
        if len(vals) != nnz or len(cols) != nnz:
            raise ValueError(f'nnz mismatch R={R}: ptr {nnz}, vals {len(vals)}, cols {len(cols)}')
        mats[R] = mats.get(R, 0) + sp.csr_matrix((vals, cols, ptr), shape=(n, n))
    return n, mats


def read_npz(path):
    """ABACUS npz atom-pair blocks -> (N, {R: scipy csr}), symmetrizing missing (j,i,-R) blocks."""
    z = np.load(path)
    ai = z['atom_info']; spc = ai[:, 0].astype(int)
    norb = [z[f'orbital_info_{s}'].shape[0] for s in spc]
    off = np.concatenate([[0], np.cumsum(norb)]); n = int(off[-1])
    blocks = {}
    for k in z.files:
        if not k.startswith('mat_'):
            continue
        a, b, x, y, w = (int(t) for t in k.split('_')[1:])
        blocks[(a, b, x, y, w)] = z[k]
    for (a, b, x, y, w), blk in list(blocks.items()):
        if (b, a, -x, -y, -w) not in blocks:
            blocks[(b, a, -x, -y, -w)] = blk.T
    acc = {}
    for (a, b, x, y, w), blk in blocks.items():
        r, c = np.nonzero(np.ones_like(blk, bool))
        acc.setdefault((x, y, w), []).append((r + off[a], c + off[b], blk.ravel()))
    mats = {}
    for R, parts in acc.items():
        rr = np.concatenate([p[0] for p in parts]); cc = np.concatenate([p[1] for p in parts])
        vv = np.concatenate([p[2] for p in parts])
        mats[R] = sp.csr_matrix((vv, (rr, cc)), shape=(n, n))
    return n, mats


def gamma(mats, n):
    g = np.zeros((n, n))
    for m in mats.values():
        g += m.toarray()
    return 0.5 * (g + g.T)


def ne_full(D, S):
    return sum(float(D[R].multiply(S[R]).sum()) for R in D if R in S)


def occ_vectors_from_A(A, nocc):
    w, V = np.linalg.eigh(A)
    return V[:, np.argsort(w)[::-1][:nocc]]


def subspace_dist(U1, U2):
    k = U1.shape[1]
    return 1.0 - float(np.sum((U1.T @ U2) ** 2)) / k if k else float('nan')


def crystal(mid, cases):
    t0 = time.time()
    sad = f'{B}/test_2k+_res/{mid}/OUT.Scf-Spinoff-H'
    n, S = read_npz(f'{sad}/output_SR.npz')
    nd, Dst = read_csr(f'{BENCH}/_oracle_csr/dm/{mid}/dmrs1_nao.csr')
    nh, Hst = read_csr(f'{BENCH}/_oracle_csr/h/{mid}/hrs1_nao.csr')
    assert n == nd == nh, (mid, n, nd, nh)
    Sg = gamma(S, n); ws, Vs = np.linalg.eigh(Sg)
    Sh = (Vs * np.sqrt(ws)) @ Vs.T
    ne_star = ne_full(Dst, S)
    A_st = Sh @ gamma(Dst, n) @ Sh / 2
    nocc = int(round(np.trace(A_st)))
    U_D = occ_vectors_from_A(A_st, nocc)
    eps_st, C_st = sla.eigh(gamma(Hst, n), Sg)
    U_H = Sh @ C_st[:, :nocc]
    # mapping check: converged D from npz must equal oracle CSR at Gamma
    _, Dnpz = read_npz(f'{sad}/output_DM0.npz')
    map_err = float(np.abs(gamma(Dnpz, n) - gamma(Dst, n)).max())
    base = dict(material_id=mid, norb=n, ne_star=ne_star, nocc_gamma=nocc, map_check=map_err,
                idem_star=float(np.linalg.norm(A_st @ A_st - A_st) / np.linalg.norm(A_st)),
                subspace_DH_star=subspace_dist(U_D, U_H))
    out = []
    for case in cases:
        rec = dict(base, case=case)
        f = f'{BENCH}/{case}/{case}__{mid}/INIT/' + ('dmrs1_nao.csr' if case in D_CASES else 'hrs1_nao.csr')
        try:
            nn, M = read_csr(os.path.realpath(f))
            assert nn == n
        except Exception as e:  # noqa: BLE001 - record and continue
            rec['error'] = repr(e)[:200]; out.append(rec); continue
        if case in D_CASES:
            A = Sh @ gamma(M, n) @ Sh / 2
            rec['ne_err'] = abs(ne_full(M, S) - ne_star) / ne_star
            rec['idem'] = float(np.linalg.norm(A @ A - A) / np.linalg.norm(A))
            rec['subspace'] = subspace_dist(occ_vectors_from_A(A, nocc), U_D)
            rec['ortho_frob'] = float(np.linalg.norm(A - A_st) / np.linalg.norm(A_st))
            lam = np.linalg.eigvalsh(A)
            rec['occ_violation'] = float((np.clip(-lam, 0, None).sum() + np.clip(lam - 1, 0, None).sum()) / nocc)
        else:
            eps, C = sla.eigh(gamma(M, n), Sg)
            rec['subspace'] = subspace_dist(Sh @ C[:, :nocc], U_H)
            rec['n_ghost'] = int(np.sum(eps < eps_st[0] - 5.0 / RY))
            d = (eps[:nocc] - eps_st[:nocc]) * RY
            rec['eig_mae_shifted_eV'] = float(np.mean(np.abs(d - d.mean())))
            rec['eig_shift_eV'] = float(d.mean())
            g_st = (eps_st[nocc] - eps_st[nocc - 1]) * RY if nocc < n else float('nan')
            g = (eps[nocc] - eps[nocc - 1]) * RY if nocc < n else float('nan')
            rec['gap_gamma_err_eV'] = abs(g - g_st)
        out.append(rec)
    for r in out:
        r['seconds'] = round(time.time() - t0, 1)
    return out


def safe(mid):
    try:
        return crystal(mid, D_CASES + H_CASES)
    except Exception as e:  # noqa: BLE001
        return [dict(case='ALL', material_id=mid, error=repr(e)[:300])]


def main():
    ids_file, outpath = sys.argv[1], sys.argv[2]
    nproc = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    ids = [x.strip() for x in open(ids_file) if x.strip()]
    fields = ['case', 'material_id', 'norb', 'ne_star', 'nocc_gamma', 'map_check', 'idem_star', 'subspace_DH_star',
              'ne_err', 'idem', 'subspace', 'ortho_frob', 'occ_violation', 'n_ghost', 'eig_mae_shifted_eV', 'eig_shift_eV', 'gap_gamma_err_eV',
              'seconds', 'error']

    with open(outpath, 'w', newline='') as fo:
        w = csv.DictWriter(fo, fieldnames=fields); w.writeheader()
        if nproc > 1:
            from multiprocessing import Pool
            with Pool(nproc) as pool:
                for recs in pool.imap_unordered(safe, ids, chunksize=1):
                    [w.writerow(r) for r in recs]; fo.flush()
        else:
            for mid in ids:
                [w.writerow(r) for r in safe(mid)]; fo.flush()


if __name__ == '__main__':
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    main()
