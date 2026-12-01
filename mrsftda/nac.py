"""Overlaps and time-derivative couplings between MRSF-TDA states (pyscf.mrsftda.TDA_MRSF)
at two geometries, for molecules and Gamma-point cells.

A spin flip p -> q of the M_S = +1 triplet |C O1 O2; C> gives the configuration L_pq.
Open-open flips (G, D, L -+ R) enter as L only; every other flip as
(L_pq + kappa Theta L_pq) / sqrt(2), kappa = +1 (singlet) or -1 (triplet), Theta exchanging
the alpha and beta strings. Each string is the base string B = C + O1 with at most one
orbital replaced; string overlaps follow from Loewdin's rule with M = S[B, B]:

    <B(i->a) | B'(j->b)> = det M (G[a, i] H[j, b] - W[j, i] (K[a, b] - S[a, b])),
    W = M^-1,  G = S[:, B] W,  H = W S[B, :],  K = S[:, B] W S[B, :].
"""
import warnings

import numpy as np
from pyscf import gto
from pyscf.mrsftda import rohf_mrsf

SQRT2 = np.sqrt(2.0)
FS_TO_AU = 41.341373335
COND_MAX = 1e6
MAX_STRINGS = 8000


class MRSFWfn:
    """Orbitals (frozen doubly occupied, then response orbitals ordered C, O1, O2, V),
    response vectors and total energies of the selected states of a TDA_MRSF result."""

    def __init__(self, td, states=None):
        occ = np.asarray(td.mo_occ)
        mask = td.get_frozen_mask()
        idx = td.response_space()[1]
        fc = np.where(~mask & (occ == 2))[0]
        self.mol = td._scf.mol
        self.nfc = len(fc)
        self.nca = int(np.count_nonzero(occ[idx] == 2))
        self.nv = int(np.count_nonzero(occ[idx] == 0))
        self.coeff = np.asarray(td.mo_coeff)[:, np.concatenate([fc, idx])]
        self.singlet = bool(td.singlet)
        self.extended = bool(td.extended)
        self.states = list(range(len(td.e)) if states is None else states)
        self.x = np.array([np.asarray(td.xy[i][0], dtype=float) for i in self.states])
        self.e_tot = np.asarray(td.e_tot, dtype=float)[self.states]

    @property
    def nc(self):
        return self.nfc + self.nca

    @property
    def key(self):
        return self.nfc, self.nca, self.nv, self.singlet, self.extended


def _apply(det, ops):
    """Apply (kind, spin-orbital) operators, rightmost first, to a sorted determinant
    (alpha p -> p, beta p -> p + nmo). Returns (sign, det) or (0, None)."""
    det = list(det)
    sign = 1
    for kind, so in reversed(ops):
        k = np.searchsorted(det, so)
        present = k < len(det) and det[k] == so
        if kind == '-':
            if not present:
                return 0, None
            del det[k]
        else:
            if present:
                return 0, None
            det.insert(k, so)
        if k % 2:
            sign = -sign
    return sign, det


def _string_key(orbs, base):
    """((i, a), sign): orbital i of the base string replaced by a, and the sign taking the
    sorted string to the one with a in the slot of i; ((-1, -1), 1) for the base string."""
    out, inn = sorted(set(base) - set(orbs)), sorted(set(orbs) - set(base))
    if not out:
        return (-1, -1), 1
    if len(out) != 1:
        raise RuntimeError('string differs from the base string by more than one orbital')
    i, a = out[0], inn[0]
    lo, hi = min(i, a), max(i, a)
    return (i, a), (-1) ** sum(1 for x in base if lo < x < hi)


_TEMPLATES = {}


def _template(nfc, nca, nv, singlet, extended):
    """Response vector -> determinants: entries (alpha string, beta string, factor, x index)
    and the string keys; depends only on the dimensions."""
    key = (nfc, nca, nv, singlet, extended)
    if key in _TEMPLATES:
        return _TEMPLATES[key]
    nc = nfc + nca
    nmo = nc + 2 + nv
    o1, o2 = nc, nc + 1
    base = list(range(nc + 1))
    tplus = list(range(nc + 2)) + [nmo + c for c in range(nc)]
    kappa = 1.0 if singlet else -1.0
    keys = {}
    rows, cols, fac, xi = [], [], [], []

    def orbital(k):
        if k < nca:
            return nfc + k
        return nc + k - nca

    def add(det, coef, ix):
        ka, sa = _string_key([s for s in det if s < nmo], base)
        kb, sb = _string_key([s - nmo for s in det if s >= nmo], base)
        rows.append(keys.setdefault(ka, len(keys)))
        cols.append(keys.setdefault(kb, len(keys)))
        fac.append(coef * sa * sb)
        xi.append(ix)

    def flip(p, q):
        return _apply(tplus, [('+', nmo + q), ('-', p)])

    def swap(det):
        a = [s for s in det if s < nmo]
        b = [s - nmo for s in det if s >= nmo]
        return (-1) ** (len(a) * len(b)), sorted(b + [nmo + s for s in a])

    def add_open(p, q, coef, ix):
        s, det = flip(p, q)
        add(det, coef * s, ix)

    def add_pair(p, q, ix):
        s, det = flip(p, q)
        add(det, s / SQRT2, ix)
        t, det2 = swap(det)
        add(det2, kappa * s * t / SQRT2, ix)

    if singlet:
        add_open(o2, o1, 1.0, 0)
        add_open(o1, o2, 1.0, 1)
        add_open(o1, o1, 1.0 / SQRT2, 2)
        add_open(o2, o2, -1.0 / SQRT2, 2)
        k = 3
    else:
        add_open(o1, o1, 1.0 / SQRT2, 0)
        add_open(o2, o2, 1.0 / SQRT2, 0)
        k = 1
    cidx = np.arange(nca)
    oidx = np.arange(nca, nca + 2)
    vidx = np.arange(nca + 2, nca + 2 + nv)
    for p, q in np.vstack((rohf_mrsf.pairs(cidx, vidx), rohf_mrsf.pairs(oidx, vidx),
                           rohf_mrsf.pairs(cidx, oidx))):
        add_pair(orbital(p), orbital(q), k)
        k += 1
    if extended:
        sg, g = flip(o2, o1)
        for c in cidx:
            for v in vidx:
                for spin, coef in ((0, 1.0), (nmo, kappa)):
                    s, det = _apply(g, [('+', spin + orbital(v)), ('-', spin + orbital(c))])
                    add(det, coef * sg * s / SQRT2, k)
                k += 1

    out = dict(rows=np.array(rows), cols=np.array(cols), fac=np.array(fac), xi=np.array(xi),
               keys=sorted(keys, key=keys.get), base=base, nx=k)
    _TEMPLATES[key] = out
    return out


def mo_overlap(w0, w1):
    """S[p, q] = <phi_p(R0) | phi_q(R1)> (lattice-summed AO overlap for cells)."""
    m0, m1 = w0.mol, w1.mol
    if getattr(m0, 'a', None) is not None and hasattr(m0, 'lattice_vectors'):
        from pyscf.pbc import gto as pgto
        s_ao = pgto.intor_cross('int1e_ovlp', m0, m1)
    else:
        s_ao = gto.intor_cross('int1e_ovlp', m0, m1)
    return w0.coeff.T @ np.asarray(s_ao).real @ w1.coeff


def string_overlaps(S, keys0, keys1, base):
    """D[s, t] = <bra string s | ket string t> for strings given by their keys."""
    B = np.asarray(base)
    M = S[np.ix_(B, B)]
    i0 = np.array([k[0] if k[0] >= 0 else B[0] for k in keys0])
    a0 = np.array([k[1] if k[1] >= 0 else B[0] for k in keys0])
    i1 = np.array([k[0] if k[0] >= 0 else B[0] for k in keys1])
    a1 = np.array([k[1] if k[1] >= 0 else B[0] for k in keys1])
    sv = np.linalg.svd(M, compute_uv=False)
    if sv[0] / max(sv[-1], 1e-300) < COND_MAX:
        W = np.linalg.inv(M)
        G = S[:, B] @ W
        H = W @ S[B, :]
        Kt = G @ S[B, :] - S
        D = np.outer(G[a0, i0], H[i1, a1]) - W[np.ix_(i1, i0)].T * Kt[np.ix_(a0, a1)]
        return np.linalg.det(M) * D

    warnings.warn(f'S[B, B] near singular (smallest singular value {sv[-1]:.1e}); '
                  'explicit determinants')

    def strings(ii, aa):
        out = np.tile(B, (len(ii), 1))
        for n, (i, a) in enumerate(zip(ii, aa)):
            out[n, np.searchsorted(B, i)] = a
        return out

    s0, s1 = strings(i0, a0), strings(i1, a1)
    D = np.empty((len(keys0), len(keys1)))
    for s in range(len(keys0)):
        D[s] = np.linalg.det(S[s0[s]][:, s1].transpose(1, 0, 2))
    return D


def state_overlap(w0, w1):
    """U[I, J] = <Psi_I(w0) | Psi_J(w1)>."""
    if w0.nc != w1.nc or w0.key[3:] != w1.key[3:]:
        raise ValueError(f'snapshots not comparable: {w0.key} vs {w1.key}')
    t0, t1 = _template(*w0.key), _template(*w1.key)
    for w, t in ((w0, t0), (w1, t1)):
        if len(t['keys']) > MAX_STRINGS:
            raise NotImplementedError(f"{len(t['keys'])} strings exceed MAX_STRINGS")
        if w.x.shape[1] != t['nx']:
            raise ValueError(f"response vector length {w.x.shape[1]}, expected {t['nx']}")

    D = string_overlaps(mo_overlap(w0, w1), t0['keys'], t1['keys'], t0['base'])
    n1 = len(t1['keys'])
    a0 = w0.x[:, t0['xi']] * t0['fac']
    U = np.empty((len(w0.x), len(w1.x)))
    for J in range(len(w1.x)):
        C1 = np.zeros((n1, n1))
        np.add.at(C1, (t1['rows'], t1['cols']), t1['fac'] * w1.x[J, t1['xi']])
        U[:, J] = a0 @ (D @ C1 @ D.T)[t0['rows'], t0['cols']]
    return U


def time_derivative_coupling(U, dt):
    """<Psi_I | d/dt Psi_J> (a.u.) at t + dt/2 from U = state_overlap at t and t + dt (fs),
    states phase-aligned (Hammes-Schiffer and Tully)."""
    return (U - U.T) / (2.0 * dt * FS_TO_AU)
