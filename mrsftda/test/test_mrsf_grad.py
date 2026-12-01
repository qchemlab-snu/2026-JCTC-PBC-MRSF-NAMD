#!/usr/bin/env python
# Copyright 2014-2026 The PySCF Developers. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import unittest
import numpy as np
from pyscf import gto, scf, dft, mrsftda

XC_BHHLYP = 'HF*0.5+0.5*B88, 1.0*LYP'
# asymmetric H2O, Bohr
GEOM = np.array([[0.0, 0.0, -0.0776], [-1.0076, 1.0076, -1.1612], [1.1, -0.95, -1.15]])
STEP = 2e-4


def make_mf(coords, xc=None, dm0=None):
    mol = gto.M(atom=[('O', coords[0]), ('H', coords[1]), ('H', coords[2])], unit='B',
                basis='6-31g', spin=2, verbose=0)
    if xc is None:
        mf = scf.ROHF(mol)
    else:
        mf = dft.ROKS(mol, xc=xc)
        mf.grids.level = 4
    mf.conv_tol = 1e-13
    mf.conv_tol_grad = 1e-10
    return mf.run(dm0)


def e_tot(mf, singlet, state):
    td = mf.TDA_MRSF()
    td.singlet = singlet
    td.kernel(nstates=3)
    return td.e_tot[state]


def fd_check(xc, singlet, state, coords=((0, 2), (2, 0))):
    mf = make_mf(GEOM, xc)
    td = mf.TDA_MRSF()
    td.singlet = singlet
    td.kernel(nstates=3)
    de = td.Gradients().kernel(state=state)
    dm0 = mf.make_rdm1()
    err = 0
    for ia, x in coords:
        e = []
        for s in (1, -1):
            c = GEOM.copy()
            c[ia, x] += s * STEP
            e.append(e_tot(make_mf(c, xc, dm0), singlet, state))
        err = max(err, abs(de[ia, x] - (e[0] - e[1]) / (2 * STEP)))
    return de, err


def h2_chain(coords=None):
    '''H10 chain, central bond stretched (Bohr), slightly distorted.'''
    if coords is None:
        rng = np.random.default_rng(7)
        x = []
        for k, r in enumerate((0.86, 0.86, 1.5, 0.86, 0.86)):
            x += [(k - 2) * 2.5 - r / 2, (k - 2) * 2.5 + r / 2]
        coords = np.zeros((10, 3))
        coords[:, 0] = np.array(x) / 0.52917721092
        coords += 0.05 * rng.standard_normal((10, 3))
    return gto.M(atom=[('H', c) for c in coords], unit='B', basis='sto-3g', spin=2,
                 verbose=0)


EMB_LABELS = ['2 H 1s', '3 H 1s', '4 H 1s', '5 H 1s', '6 H 1s', '7 H 1s']


def run_emb(mol, singlet=True, dm0=None):
    from pyscf.mcscf import avas
    from pyscf.mrsftda import mrsf_grad
    mf = scf.ROHF(mol)
    mf.conv_tol = 1e-13
    mf.conv_tol_grad = 1e-9
    mf.kernel(dm0)
    av = avas.AVAS(mf, EMB_LABELS, threshold=0.1, openshell_option=3, minao='sto-3g',
                   canonicalize=False, verbose=0)
    ncas, nelecas, mo = av.kernel()
    td = mrsftda.TDA_MRSF(mf, mo_coeff=mo, mo_occ=mf.mo_occ,
                          frozen=mrsf_grad.avas_frozen(mol, ncas, nelecas, mo.shape[1]))
    td.singlet = singlet
    td.kernel(nstates=3)
    return mf, av, td


class KnownValues(unittest.TestCase):
    def test_embedded(self):
        mol = h2_chain()
        coords = mol.atom_coords()
        mf, av, td = run_emb(mol)
        dm0 = mf.make_rdm1()
        for singlet, state in ((True, 1), (False, 0)):
            av, td = run_emb(mol, singlet)[1:]
            de = td.Gradients(avas=av).kernel(state=state)
            self.assertAlmostEqual(abs(de.sum(0)).max(), 0, 9)
            for ia, x in ((4, 0), (6, 1)):
                e = []
                for s in (1, -1):
                    c = coords.copy()
                    c[ia, x] += s * STEP
                    e.append(run_emb(h2_chain(c), singlet, dm0)[2].e_tot[state])
                self.assertAlmostEqual(de[ia, x], (e[0] - e[1]) / (2 * STEP), 6)

    def test_embedded_scanner(self):
        mol = h2_chain()
        mf, av, td = run_emb(mol)
        de_ref = td.Gradients(avas=av).kernel(state=1)
        e_ref = td.e_tot[1]
        coords = mol.atom_coords()
        mf, av, td = run_emb(h2_chain(coords + .02))
        scanner = td.Gradients(avas=av).as_scanner(state=1)
        e, de = scanner(h2_chain(coords))
        self.assertAlmostEqual(e, e_ref, 8)
        self.assertAlmostEqual(abs(de - de_ref).max(), 0, 6)

    def test_rotated_orbitals(self):
        # any rotation inside core / active closed / open / active virtual / frozen virtual
        # (here also a reordering of the core) leaves Omega and its gradient unchanged
        import scipy.linalg
        rng = np.random.default_rng(3)

        def rotate(mo, labels):
            mo = mo.copy()
            for lab in np.unique(labels):
                i = np.where(labels == lab)[0]
                if len(i) > 1:
                    k = rng.standard_normal((len(i), len(i)))
                    mo[:, i] = mo[:, i].dot(scipy.linalg.expm(.7 * (k - k.T)))
            return mo

        mf, av, td = run_emb(h2_chain())
        de_ref = td.Gradients(avas=av).kernel(state=1)
        occ = np.asarray(td.mo_occ)
        frozen = ~td.get_frozen_mask()
        mo = rotate(np.asarray(td.mo_coeff), 2 * occ + frozen)
        core = np.where((occ == 2) & frozen)[0]
        mo[:, core] = mo[:, core[::-1]]
        td2 = mrsftda.TDA_MRSF(mf, mo_coeff=mo, mo_occ=mf.mo_occ, frozen=td.frozen)
        td2.kernel(nstates=3)
        self.assertAlmostEqual(td2.e[1], td.e[1], 10)
        de = td2.Gradients(avas=av).kernel(state=1)
        self.assertAlmostEqual(abs(de - de_ref).max(), 0, 9)

        mf = make_mf(GEOM)
        de_ref = mf.TDA_MRSF().Gradients().kernel(state=1)
        td2 = mrsftda.TDA_MRSF(mf, mo_coeff=rotate(mf.mo_coeff, mf.mo_occ), mo_occ=mf.mo_occ)
        td2.kernel(nstates=3)
        self.assertAlmostEqual(abs(td2.Gradients().kernel(state=1) - de_ref).max(), 0, 9)

    def test_pbc_gdf(self):
        # GDF: integral derivatives by finite differences; mf wrapped (newton) as in TSH runs
        from pyscf.pbc import gto as pgto, scf as pscf

        def run(coords, dm0=None, newton=False):
            cell = pgto.M(atom=[('H', c) for c in coords], a=np.diag([6., 6., 9.]), unit='B',
                          basis='gth-szv', pseudo='gth-pade', spin=2, verbose=0)
            mf = pscf.ROHF(cell).density_fit()
            mf.exxdiv = None
            mf.with_df.exxdiv = None
            mf.conv_tol = 1e-12
            mf.conv_tol_grad = 1e-9
            if newton:
                mf = mf.newton()
            mf.run(dm0)
            td = mrsftda.TDA_MRSF(mf)
            td.conv_tol = 1e-12
            td.kernel(nstates=3)
            return mf, td

        coords = np.array([[0, 0, 0], [0, 0, 1.5], [0, .2, 5.9], [.1, 0, 7.6]])
        mf, td = run(coords, newton=True)
        g = td.Gradients()
        g.fd_step = 2e-4
        de = g.kernel(state=1)
        self.assertIs(mf.with_df.cell, mf.cell)
        self.assertIs(mf._scf.with_df.cell, mf.cell)
        e = []
        for s in (1, -1):
            c = coords.copy()
            c[1, 2] += s * 2e-4
            e.append(run(c, mf.make_rdm1())[1].e_tot[1])
        self.assertAlmostEqual(de[1, 2], (e[0] - e[1]) / 4e-4, 7)

    def test_frozen_needs_avas(self):
        mf = make_mf(GEOM)
        td = mf.TDA_MRSF(frozen=[0])
        with self.assertRaises(NotImplementedError):
            td.Gradients().kernel(state=1)

    def test_hf_singlet(self):
        de, err = fd_check(None, True, 1)
        self.assertAlmostEqual(err, 0, 6)
        self.assertAlmostEqual(abs(de.sum(0)).max(), 0, 9)

    def test_hf_triplet(self):
        de, err = fd_check(None, False, 0)
        self.assertAlmostEqual(err, 0, 6)

    def test_hf_s0(self):
        de, err = fd_check(None, True, 0)
        self.assertAlmostEqual(err, 0, 6)

    def test_bhhlyp_singlet(self):
        de, err = fd_check(XC_BHHLYP, True, 1)
        self.assertAlmostEqual(err, 0, 7)

    def test_bhhlyp_triplet(self):
        de, err = fd_check(XC_BHHLYP, False, 0)
        self.assertAlmostEqual(err, 0, 7)

    def test_scanner(self):
        mf = make_mf(GEOM)
        g = mf.TDA_MRSF().Gradients()
        de_ref = g.kernel(state=1)
        e_ref = g.base.e_tot[1]
        scanner = mf.TDA_MRSF().Gradients().as_scanner(state=1)
        c = GEOM.copy()
        c[0, 2] += .05
        scanner(scanner.mol.set_geom_(c, unit='B', inplace=False))
        e, de = scanner(scanner.mol.set_geom_(GEOM, unit='B', inplace=False))
        self.assertAlmostEqual(e, e_ref, 8)
        self.assertAlmostEqual(abs(de - de_ref).max(), 0, 6)

    def test_not_implemented(self):
        mf = make_mf(GEOM)
        with self.assertRaises(NotImplementedError):
            mf.TDA_MRSF(extended=True).Gradients().kernel(state=1)
        td = mf.TDA_MRSF()
        td.spc = False
        with self.assertRaises(NotImplementedError):
            td.Gradients().kernel(state=1)


if __name__ == '__main__':
    print('Full tests for MRSF-TDA gradients')
    unittest.main()
