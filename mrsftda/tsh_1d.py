"""Trajectory surface hopping with MRSF-TDDFT for one-dimensional periodic chains.

The system is a chain of diatomic fragments along x; the excitation is localized on
the central fragment. Electronic structure: Gamma-point ROKS, AVAS active space and
MRSF-TDA (pyscf.mrsftda.TDA_MRSF) in it, the other orbitals frozen. Nuclei move along
x only. Forces are central finite differences, nonadiabatic couplings come from state
overlaps between consecutive steps (nac.py), and hops follow Tully's fewest-switches
algorithm.

Units: Bohr, Hartree and atomic time internally; Angstrom and fs at the interface.
"""
import bisect
import multiprocessing
import os
import random
import warnings
from collections import namedtuple

import numpy as np
from scipy.optimize import linear_sum_assignment
from pyscf import lib, scf
from pyscf.data.nist import BOHR, HARTREE2EV
from pyscf.mcscf import avas
from pyscf.mrsftda import TDA_MRSF
from pyscf.pbc import gto as pgto

from mrsfpbc import nac, ref_builder
from mrsfpbc import active_space_helper as act
from mrsfpbc.nac import FS_TO_AU

ANG_TO_BOHR = 1.0 / BOHR
AMU_TO_ME = 1822.888486192
KB_AU = 3.16681e-6
ATOMIC_MASS = {'H': 1.008, 'Li': 6.941}

CONV_TOL = 1e-12
CONV_TOL_LOOSE = 1e-10
MIN_SOMO_WEIGHT = 0.6
MAX_RETRIES = 100
MAX_FORCE = 0.5
MAX_HOP_GAP = 10.0 / HARTREE2EV

CellSpec = namedtuple('CellSpec', 'symbols lattice basis pseudo precision mesh')


# ----------------------------------------------------------------------------
# Chain geometry
# ----------------------------------------------------------------------------

def _cell_spec(cell):
    return CellSpec(tuple(a[0] for a in cell._atom), cell.lattice_vectors(),
                    cell.basis, cell.pseudo, cell.precision, cell.mesh)


def _make_cell(spec, coords):
    """Triplet cell with the settings of `spec` at coordinates `coords` (Bohr)."""
    cell = pgto.Cell()
    cell.atom = list(zip(spec.symbols, np.asarray(coords)))
    cell.a = spec.lattice
    cell.unit = 'Bohr'
    cell.basis = spec.basis
    cell.pseudo = spec.pseudo
    cell.precision = spec.precision
    cell.mesh = spec.mesh
    cell.spin = 2
    cell.verbose = 0
    cell.build()
    return cell


def _masses(symbols):
    return np.array([ATOMIC_MASS[s] for s in symbols])


def _center_pair(natm):
    i = 2 * (natm // 4)
    return i, i + 1


def _bond_lengths(coords):
    return coords[1::2, 0] - coords[0::2, 0]


def _center_deficit(coords):
    """By how much (Angstrom) the central bond is shorter than the longest bond."""
    bonds = _bond_lengths(coords) / ANG_TO_BOHR
    return max(0.0, bonds.max() - bonds[len(bonds) // 2])


def _stretch_center(coords, symbols, stretch):
    """Coordinates with the central bond longer by `stretch` (Angstrom), its centre of mass fixed."""
    coords = np.array(coords, dtype=float)
    i, j = _center_pair(len(coords))
    mi, mj = _masses([symbols[i], symbols[j]])
    coords[i, 0] -= stretch * ANG_TO_BOHR * mj / (mi + mj)
    coords[j, 0] += stretch * ANG_TO_BOHR * mi / (mi + mj)
    return coords


def _fragment_centers(coords, symbols):
    """Centres of mass of the fragments along x (Bohr)."""
    m = _masses(symbols)
    return (m[0::2] * coords[0::2, 0] + m[1::2] * coords[1::2, 0]) / (m[0::2] + m[1::2])


def _chain_coords(coords, symbols, bonds, centers):
    """Coordinates with fragment bond lengths `bonds` about the centres `centers` (Bohr)."""
    coords = np.array(coords, dtype=float)
    m = _masses(symbols)
    m1, m2 = m[0::2], m[1::2]
    coords[0::2, 0] = centers - bonds * m2 / (m1 + m2)
    coords[1::2, 0] = centers + bonds * m1 / (m1 + m2)
    return coords


def _label_atoms(labels):
    if not labels:
        return None
    return sorted({int(label.split()[0]) for label in labels})


def _root(label):
    if label[0] not in 'sS':
        raise ValueError(f'only singlet states are supported, got {label}')
    return int(label[1:])


# ----------------------------------------------------------------------------
# Reference SCF and active space
# ----------------------------------------------------------------------------

def _mom_occupation(mo_occ):
    mo_occ = np.asarray(mo_occ)
    return np.array([mo_occ > 0, mo_occ > 1], dtype=float)


def _roks(cell, calc, init_guess=None, mom_ref=None):
    kwargs = dict(xc=calc.xc, init_guess=init_guess, conv_tol=CONV_TOL,
                  conv_tol_loose=CONV_TOL_LOOSE, verbose=calc.verbose)
    if mom_ref is None:
        return ref_builder.run_roks(cell, **kwargs)
    mo_coeff, mo_occ = mom_ref
    return ref_builder.run_roks(cell, mom=True, mo_coeff=mo_coeff,
                                occ=_mom_occupation(mo_occ), **kwargs)


def _alignment_reference(coords, calc):
    """ROKS with a stretched central bond; its orbitals are the initial MOM reference."""
    i, _ = _center_pair(len(coords))
    deficit = _center_deficit(coords)
    stretch = 0.40 + deficit if calc.spec.symbols[i] == 'Li' else 2 * (0.20 + deficit)
    cell = _make_cell(calc.spec, _stretch_center(coords, calc.spec.symbols, stretch))
    return ref_builder.run_roks(cell, xc=calc.xc, verbose=calc.verbose)


def _somo_weight(kmf, center_atoms):
    """Smallest Mulliken population of a singly occupied orbital on the central atoms."""
    if center_atoms is None:
        return -np.inf
    ao = [k for k, lab in enumerate(kmf.cell.ao_labels(fmt=False)) if lab[0] in center_atoms]
    somo = kmf.mo_coeff[:, np.asarray(kmf.mo_occ) == 1]
    if somo.shape[1] == 0:
        return -np.inf
    s_somo = kmf.get_ovlp() @ somo
    return np.einsum('mi,mi->i', somo[ao].conj(), s_somo[ao]).real.min()


def _check_active_space(kmf, calc):
    """AVAS orbitals of kmf and the list of failed checks."""
    obj = avas.AVAS(kmf, calc.active_labels, threshold=calc.threshold, openshell_option=3,
                    minao=kmf.cell.basis, canonicalize=calc.canonicalize,
                    with_iao=calc.with_iao, verbose=0)
    obj.kernel()
    failed = []
    if obj.ncas != calc.nact:
        failed.append(f'nact={obj.ncas}')
    if int(np.sum(obj.nelecas)) != calc.ne_act:
        failed.append(f'ne_act={int(np.sum(obj.nelecas))}')
    if calc.center_atoms is not None:
        weight = _somo_weight(kmf, calc.center_atoms)
        if weight < MIN_SOMO_WEIGHT:
            failed.append(f'SOMO weight on centre={weight:.3f}')
    return np.asarray(obj.mo_coeff), failed


def scf_with_active_space_check(cell, calc, mom_ref=None, init_guess=None,
                                stretch_schedule=None, label=''):
    """ROKS whose AVAS space has the requested size and both open shells on the centre.

    If the first solution fails, it is restarted by MOM from references with the
    central bond increasingly stretched. Returns (kmf, AVAS orbitals, stretch) where
    stretch is None (first attempt passed), the stretch used (Angstrom), or nan (no
    attempt passed; the solution most localized on the centre is returned).
    """
    kmf = _roks(cell, calc, init_guess, mom_ref)
    orbs, failed = _check_active_space(kmf, calc)
    if not failed:
        return kmf, orbs, None
    warnings.warn(f'[{label}] {"; ".join(failed)}; retrying from stretched references')

    best = (kmf, orbs, _somo_weight(kmf, calc.center_atoms))
    if stretch_schedule is None:
        stretch_schedule = 0.20 + 0.10 * np.arange(MAX_RETRIES)
    coords = cell.atom_coords()
    deficit = _center_deficit(coords)

    for stretch in stretch_schedule:
        ref_coords = _stretch_center(coords, calc.spec.symbols, stretch + deficit)
        ref = _roks(_make_cell(calc.spec, ref_coords), calc)
        if not ref.converged:
            continue
        guesses = [ref.make_rdm1()] + ([init_guess] if init_guess is not None else []) + [None]
        for guess in guesses:
            kmf = _roks(cell, calc, guess, (ref.mo_coeff, ref.mo_occ))
            orbs, failed = _check_active_space(kmf, calc)
            if not failed:
                return kmf, orbs, float(stretch)
            weight = _somo_weight(kmf, calc.center_atoms)
            if weight > best[2]:
                best = (kmf, orbs, weight)

    warnings.warn(f'[{label}] no stretched reference passed; '
                  f'using the best solution (SOMO weight={best[2]:.3f})')
    return best[0], best[1], np.nan


def embedded_mrsf(kmf, orbs, calc):
    """MRSF-TDA singlets in the active orbitals orbs[:, ncore:ncore + nact], the rest frozen."""
    occ = np.sort(np.asarray(kmf.mo_occ, dtype=float))[::-1]
    ncore = int(np.count_nonzero(occ == 2)) - (calc.ne_act - 2) // 2
    frozen = list(range(ncore)) + list(range(ncore + calc.nact, len(occ)))
    td = TDA_MRSF(kmf, mo_coeff=orbs, mo_occ=occ, frozen=frozen)
    td.verbose = 0
    td.kernel(nstates=max(calc.roots) + 1)
    return td


def single_point_energies(coords, calc, mom_ref=None, init_guess=None,
                          stretch_schedule=None, label=''):
    """Total energies (Eh) of calc.state_list at `coords` (Bohr), and the SCF stretch used."""
    cell = _make_cell(calc.spec, coords)
    kmf, orbs, stretch = scf_with_active_space_check(cell, calc, mom_ref, init_guess,
                                                     stretch_schedule, label)
    td = embedded_mrsf(kmf, orbs, calc)
    return td.e_tot[calc.roots], stretch


# ----------------------------------------------------------------------------
# Forces
# ----------------------------------------------------------------------------

def _available_cpus():
    if 'SLURM_CPUS_PER_TASK' in os.environ:
        return int(os.environ['SLURM_CPUS_PER_TASK'])
    return len(os.sched_getaffinity(0))


def _set_threads(n):
    for var in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        os.environ[var] = str(n)
    os.environ['HDF5_USE_FILE_LOCKING'] = 'FALSE'
    lib.num_threads(n)


def _atom_force(atom, coords, calc, mom_ref, init_guess, n_threads):
    _set_threads(n_threads)
    h = calc.dx * ANG_TO_BOHR
    energies = []
    for sign in (-1, 1):
        x = np.array(coords, dtype=float)
        x[atom, 0] += sign * h
        e, _ = single_point_energies(x, calc, mom_ref, init_guess,
                                     label=f'grad atom={atom} {sign:+d}')
        energies.append(e)
    return atom, -(energies[1] - energies[0]) / (2 * h)


class NumericalGradientCalculator:
    """Electronic-structure settings and central-difference forces along the chain axis.

    state_list     : singlet labels 's0', 's1', ...
    active_labels  : AO labels defining the AVAS active space
    central_labels : AO labels of the central fragment (open-shell localization check)
    nact, ne_act   : number of active orbitals and electrons
    dx             : finite-difference displacement (Angstrom)
    """

    def __init__(self, cell, state_list, active_labels, nact, ne_act, central_labels=None,
                 dx=1e-4, xc=None, threshold=0.2, canonicalize=False, with_iao=True,
                 mom=True, verbose=0):
        self.spec = _cell_spec(cell)
        self.state_list = list(state_list)
        self.roots = [_root(s) for s in self.state_list]
        self.active_labels = list(active_labels)
        self.central_labels = central_labels
        self.center_atoms = _label_atoms(central_labels)
        self.nact = nact
        self.ne_act = ne_act
        self.dx = dx
        self.xc = xc
        self.threshold = threshold
        self.canonicalize = canonicalize
        self.with_iao = with_iao
        self.mom = mom
        self.verbose = verbose

    def forces(self, coords, kmf):
        """Forces (Eh/bohr) along x, shape (nstate, natm); kmf is the SCF solution at coords."""
        natm = len(coords)
        ncpu = _available_cpus()
        nproc = min(natm, ncpu)
        mom_ref = (kmf.mo_coeff, np.asarray(kmf.mo_occ)) if self.mom else None
        tasks = [(atom, coords, self, mom_ref, kmf.make_rdm1(), max(1, ncpu // nproc))
                 for atom in range(natm)]
        with multiprocessing.get_context('spawn').Pool(nproc, maxtasksperchild=1) as pool:
            results = pool.starmap(_atom_force, tasks)

        forces = np.zeros((len(self.state_list), natm))
        for atom, f in results:
            forces[:, atom] = f
        if np.abs(forces).max() > MAX_FORCE:
            warnings.warn(f'force magnitude exceeds {MAX_FORCE} Eh/bohr')
        return forces


# ----------------------------------------------------------------------------
# Surface hopping
# ----------------------------------------------------------------------------

def align_nacm(nacm, nacm_prev, tol=1e-5):
    """Flip couplings whose sign changed with respect to the previous step."""
    flip = ((np.abs(nacm) > tol) & (np.abs(nacm_prev) > tol)
            & (np.real(nacm_prev * np.conj(nacm)) < 0))
    return np.where(flip, -nacm, nacm)


def propagate_rk4(c, e0, e1, d0, d1, dtau):
    """Integrate dc/dt = -(iE + d) c over dtau (fs), E and d linear in time; c is renormalized."""
    h = dtau * FS_TO_AU

    def generator(f):
        return -1j * np.diag((1 - f) * e0 + f * e1) - ((1 - f) * d0 + f * d1)

    m0, mh, m1 = generator(0.0), generator(0.5), generator(1.0)
    k1 = h * m0 @ c
    k2 = h * mh @ (c + 0.5 * k1)
    k3 = h * mh @ (c + 0.5 * k2)
    k4 = h * m1 @ (c + k3)
    c = c + (k1 + 2 * k2 + 2 * k3 + k4) / 6
    return c / np.linalg.norm(c)


def hop_probabilities(c, nacm, active, dtau):
    """Fewest-switches probabilities out of the active state during dtau (fs)."""
    g = (2 * dtau * FS_TO_AU * np.real(np.conj(c[active]) * c * nacm[active])
         / np.abs(c[active])**2)
    g[active] = 0.0
    return np.clip(g, 0.0, None)


def attempt_hop(probs, active, energies, masses, velocities):
    """Stochastic hop; velocities are rescaled uniformly, hops without enough kinetic energy are frustrated."""
    total = probs.sum()
    if total <= 0.0:
        return active, velocities
    threshold = min(1.0, total)
    r = random.random()
    if r > threshold:
        return active, velocities

    dest = [k for k in range(len(probs)) if k != active]
    k = bisect.bisect(np.cumsum(probs[dest]).tolist(), r * total / threshold)
    target = dest[min(k, len(dest) - 1)]

    gap = energies[target] - energies[active]
    ekin = kinetic_energy(masses, velocities)
    if ekin < gap or gap > MAX_HOP_GAP:
        return active, velocities
    return target, velocities * np.sqrt(max(0.0, 1.0 - gap / ekin))


def apply_decoherence(c, energies, active, dtau, ekin, C=0.1, ekin_min=1e-3):
    """Energy-based decoherence correction, Granucci & Persico, J. Chem. Phys. 126, 134114 (2007)."""
    h = dtau * FS_TO_AU
    ekin = max(ekin, ekin_min)
    for j in range(len(c)):
        if j != active:
            gap = abs(energies[j] - energies[active])
            c[j] *= np.exp(-h * gap / (1.0 + C / ekin))
    pop_inactive = np.sum(np.abs(c)**2) - np.abs(c[active])**2
    c[active] *= np.sqrt(1.0 - pop_inactive) / np.abs(c[active])
    return c


def initial_velocities(masses, temperature, cm_motion=False):
    """Maxwell-Boltzmann relative velocity of every fragment with a random sign (bohr/a.u.)."""
    v = np.zeros(len(masses))
    for i in range(0, len(masses), 2):
        m1, m2 = masses[i], masses[i + 1]
        mu = m1 * m2 / (m1 + m2)
        v_rel = abs(np.random.normal(0, np.sqrt(KB_AU * temperature / mu)))
        v_rel *= np.random.choice([1, -1])
        v[i] = m2 / (m1 + m2) * v_rel
        v[i + 1] = -m1 / (m1 + m2) * v_rel
    if not cm_motion:
        v -= np.sum(masses * v) / np.sum(masses)
    return v


def kinetic_energy(masses, velocities):
    return 0.5 * np.sum(masses * velocities**2)


def kinetic_temperature(masses, velocities, cm_motion=False):
    dof = len(velocities) - (0 if cm_motion else 1)
    return 2 * kinetic_energy(masses, velocities) / (dof * KB_AU)


def align_phases(w0, w1):
    """Flip states of w1 to overlap positively with their best matches in w0; returns the overlaps."""
    U = nac.state_overlap(w0, w1)
    row, col = linear_sum_assignment(-np.abs(U))
    flip = col[U[row, col] < 0]
    w1.x[flip] *= -1
    U[:, flip] *= -1
    return U


def _state_charges(kmf, td, root):
    c = td.mo_coeff
    dm = c @ (np.diag(td.mo_occ) + td.trans_rdm1(root, root)) @ c.T
    return scf.hf.mulliken_pop(kmf.cell, dm, kmf.get_ovlp(), verbose=0)[1]


def run_tsh(cell, init_state, grad_calc, nsteps=5, dt=0.5, dtau=1e-5, temperature=300.0,
            velocities=None, align_init=True, deco=False, C=0.1, bomd=False, cm_motion=False,
            wrap_pbc=False, output_freq=1, save_xyz=True, save_data=True):
    """Surface hopping trajectory along the chain axis.

    cell       : initial geometry
    init_state : initially populated state, e.g. 's1'
    grad_calc  : NumericalGradientCalculator holding the electronic-structure settings
    dt, dtau   : nuclear and electronic time steps (fs)
    velocities : initial velocities (bohr/a.u.); Maxwell-Boltzmann at `temperature` if None
    align_init : start the SCF by MOM from a reference with a stretched central bond
    deco, C    : energy-based decoherence correction and its parameter (Eh)
    bomd       : Born-Oppenheimer dynamics on init_state (no hopping)
    wrap_pbc   : wrap x coordinates into the unit cell
    """
    calc = grad_calc
    states = calc.state_list
    roots = calc.roots
    masses = _masses(calc.spec.symbols) * AMU_TO_ME
    box = calc.spec.lattice[0, 0]
    dt_au = dt * FS_TO_AU
    nsub = int(round(dt / dtau))

    coords = cell.atom_coords()
    if velocities is None:
        v = initial_velocities(masses, temperature, cm_motion)
    else:
        v = np.array(velocities, dtype=float)

    mom_ref, guess = None, None
    if align_init:
        ref = _alignment_reference(coords, calc)
        mom_ref, guess = (ref.mo_coeff, ref.mo_occ), ref.make_rdm1()
    cell0 = _make_cell(calc.spec, coords)
    kmf0, orbs0, _ = scf_with_active_space_check(cell0, calc, mom_ref, guess, label='init')
    w0 = nac.MRSFWfn(embedded_mrsf(kmf0, orbs0, calc), roots)
    forces = calc.forces(coords, kmf0)

    state = init_state
    c = np.zeros(len(states), dtype=complex)
    c[states.index(state)] = 1.0
    nacm0 = None
    trajectory = []
    print(f'Initial state: {state}')

    for step in range(1, nsteps + 1):
        v += 0.5 * forces[states.index(state)] / masses * dt_au
        coords[:, 0] += v * dt_au
        if wrap_pbc:
            coords[:, 0] %= box

        cell1 = _make_cell(calc.spec, coords)
        mom_ref = (kmf0.mo_coeff, kmf0.mo_occ) if calc.mom else None
        kmf1, orbs1, stretch = scf_with_active_space_check(
            cell1, calc, mom_ref, kmf0.make_rdm1(), label=f'step {step}')
        if stretch is not None:
            print(f'[step {step}] SCF from stretched reference ({stretch})')
        s_ao = pgto.intor_cross('int1e_ovlp', cell1, cell0)
        orbs1 = act.track_mo_space(s_ao, orbs1, orbs0)[0]

        td1 = embedded_mrsf(kmf1, orbs1, calc)
        w1 = nac.MRSFWfn(td1, roots)
        e0, e1 = w0.e_tot, w1.e_tot

        if not bomd:
            nacm1 = nac.time_derivative_coupling(align_phases(w0, w1), dt)
            if nacm0 is not None:
                nacm1 = align_nacm(nacm1, nacm0)
            d0 = nacm1 if nacm0 is None else nacm0

            shift = e0.mean()
            for k in range(nsub):
                fa, fb = k / nsub, (k + 1) / nsub
                ea = e0 - shift + (e1 - e0) * fa
                eb = e0 - shift + (e1 - e0) * fb
                da, db = d0 + (nacm1 - d0) * fa, d0 + (nacm1 - d0) * fb
                c = propagate_rk4(c, ea, eb, da, db, dtau)

                active = states.index(state)
                if deco:
                    apply_decoherence(c, eb, active, dtau, kinetic_energy(masses, v), C)
                probs = hop_probabilities(c, db, active, dtau)
                target, v = attempt_hop(probs, active, eb, masses, v)
                if target != active:
                    print(f'Hop! {state} -> {states[target]}')
                    state = states[target]

            for j, sj in enumerate(states):
                for k, sk in enumerate(states):
                    print(f'NAC {sj}-{sk} = {nacm1[j, k]}')
            nacm0 = nacm1

        for j, s in enumerate(states):
            print(f'TD coeff^2 {s} = {abs(c[j])**2}')
        print(f'Reference energy = {td1.e_ref}')
        for s, root in zip(states, roots):
            print(f'Excitation energy {s} = {td1.e[root]}')
        for atom, q in enumerate(_state_charges(kmf1, td1, _root(state))):
            print(f'Charge of atom {atom}: {q}')

        forces = calc.forces(coords, kmf1)
        i = states.index(state)
        v += 0.5 * forces[i] / masses * dt_au

        e_kin = kinetic_energy(masses, v)
        e_pot = e1[i]
        temp = kinetic_temperature(masses, v, cm_motion)
        for f, r in enumerate(np.abs(_bond_lengths(coords)) / ANG_TO_BOHR):
            print(f'R_mol{f} = {r:.4f}')

        trajectory.append({
            'step': step,
            'time': step * dt,
            'elec_state': state,
            'coords': coords / ANG_TO_BOHR,
            'potential_energy': e_pot,
            'kinetic_energy': e_kin,
            'total_energy': e_pot + e_kin,
            'temperature_1d': temp,
        })
        if step % output_freq == 0:
            print(f'Step {step:3d}: Electronic state={state}, E_pot={e_pot:.6f}, '
                  f'E_kin={e_kin:.6f}, E_tot={e_pot + e_kin:.6f}, T={temp:.1f} K\n', flush=True)

        cell0, kmf0, orbs0, w0 = cell1, kmf1, orbs1, w1

    if save_xyz:
        save_trajectory_xyz(trajectory, 'trajectory.xyz', calc.spec.symbols)
    if save_data:
        save_trajectory_data(trajectory, 'data.txt')
    return trajectory


# ----------------------------------------------------------------------------
# Initial conditions
# ----------------------------------------------------------------------------

def harmonic_force_constant(cell_eq, grad_calc, state=0, delta=1e-2, R_eq_ang=None,
                            center_offset_ang=0.01, lock_stretch=False):
    """Force constant (Eh/bohr^2) of the central bond by a three-point energy difference.

    The side bonds are fixed at R_eq; the central bond is R_eq + center_offset_ang and
    displaced by +-delta (Angstrom). With lock_stretch, the displaced points use the
    stretched SCF reference found for the middle point.
    """
    calc = grad_calc
    symbols = calc.spec.symbols
    coords_eq = cell_eq.atom_coords()
    nfrag = len(coords_eq) // 2
    r_eq = R_eq_ang * ANG_TO_BOHR if R_eq_ang is not None else abs(_bond_lengths(coords_eq)[0])
    centers = _fragment_centers(coords_eq, symbols)
    i_state = state if isinstance(state, int) else calc.state_list.index(state)

    def coords_at(r_center):
        bonds = np.full(nfrag, r_eq)
        bonds[nfrag // 2] = r_center
        return _chain_coords(coords_eq, symbols, bonds, centers)

    align = _alignment_reference(coords_eq, calc)
    bonds = np.full(nfrag, r_eq)
    bonds[nfrag // 2] += center_offset_ang * ANG_TO_BOHR
    kmf_ref = ref_builder.run_roks(
        _make_cell(calc.spec, _chain_coords(coords_eq, symbols, bonds, centers)),
        xc=calc.xc, init_guess=align.make_rdm1(), mom=True, mo_coeff=align.mo_coeff,
        occ=_mom_occupation(align.mo_occ), verbose=calc.verbose)
    mom_ref = (align.mo_coeff, np.asarray(align.mo_occ)) if calc.mom else None
    guess = kmf_ref.make_rdm1()

    r0 = r_eq + center_offset_ang * ANG_TO_BOHR
    h = delta * ANG_TO_BOHR
    e0, s0 = single_point_energies(coords_at(r0), calc, mom_ref, guess, label='k R0')
    locked = lock_stretch and s0 is not None and not np.isnan(s0)
    schedule = [s0] if locked else None
    ep, sp = single_point_energies(coords_at(r0 + h), calc, mom_ref, guess, schedule, 'k R+')
    em, sm = single_point_energies(coords_at(r0 - h), calc, mom_ref, guess, schedule, 'k R-')
    if not (s0 == sp == sm):
        warnings.warn(f'SCF references differ between the three points ({s0}, {sp}, {sm})')

    k = (ep[i_state] - 2 * e0[i_state] + em[i_state]) / h**2
    print(f'dE/dR = {(ep[i_state] - em[i_state]) / (2 * h):+.6e} Eh/bohr, '
          f'k = {k:.6e} Eh/bohr^2')
    return k, r_eq


def sample_wigner_1d(omega, mu, q_eq, temperature=0.0):
    """(q, p) from the Wigner distribution of a harmonic oscillator (thermal if temperature > 0)."""
    therm = 1.0 / np.tanh(omega / (2 * KB_AU * temperature)) if temperature > 0 else 1.0
    q = np.random.normal(q_eq, np.sqrt(therm / (2 * mu * omega)))
    p = np.random.normal(0.0, np.sqrt(therm * mu * omega / 2))
    return q, p


def sample_wigner_initial_conditions(cell_eq, grad_calc=None, R_eq_ang=None, k_single=None,
                                     omega_single=None, state=0, delta=1e-2, temperature=300.0,
                                     center_offset_ang=0.01):
    """Independent Wigner sampling of every fragment bond about R_eq.

    The frequency is taken from omega_single, else from k_single, else from
    harmonic_force_constant. Returns the sampled cell, velocities (bohr/a.u.) and a
    dict with the sampled bonds and momenta.
    """
    symbols = [a[0] for a in cell_eq._atom]
    coords_eq = cell_eq.atom_coords()
    nfrag = len(coords_eq) // 2
    m1, m2 = _masses(symbols[:2]) * AMU_TO_ME
    mu = m1 * m2 / (m1 + m2)
    r_eq = R_eq_ang * ANG_TO_BOHR if R_eq_ang is not None else abs(_bond_lengths(coords_eq)[0])

    if omega_single is None:
        if k_single is None:
            if grad_calc is None:
                raise ValueError('one of omega_single, k_single or grad_calc is required')
            k_single, _ = harmonic_force_constant(cell_eq, grad_calc, state, delta, R_eq_ang,
                                                  center_offset_ang)
        if k_single <= 0:
            warnings.warn(f'k_single = {k_single:.6e} <= 0; using |k_single|')
            k_single = abs(k_single)
        omega_single = np.sqrt(k_single / mu)

    qp = np.array([sample_wigner_1d(omega_single, mu, r_eq, temperature) for _ in range(nfrag)])
    bonds, momenta = qp[:, 0], qp[:, 1]
    coords = _chain_coords(coords_eq, symbols, bonds, _fragment_centers(coords_eq, symbols))
    cell = _make_cell(_cell_spec(cell_eq), coords)

    v_rel = momenta / mu
    velocities = np.zeros(2 * nfrag)
    velocities[0::2] = -m2 / (m1 + m2) * v_rel
    velocities[1::2] = m1 / (m1 + m2) * v_rel

    print(f'Wigner sampling: omega = {omega_single:.6e} a.u. '
          f'({omega_single * 219474.63:.1f} cm^-1), T = {temperature:.1f} K')
    print('Sampled bonds (Angstrom): ' + ' '.join(f'{b:.4f}' for b in bonds / ANG_TO_BOHR))
    info = {'R_eq_bohr': r_eq, 'bonds_bohr': bonds, 'momenta': momenta,
            'omega_single': omega_single, 'k_single': k_single, 'mu': mu}
    return cell, velocities, info


def find_initial_state_by_tdm(cell, grad_calc, polarization='isotropic', align_init=True):
    """Excited state with the largest transition dipole from s0.

    polarization: 'isotropic' (|mu|^2), 'chain' (mu_x^2) or 'perp' (mu_y^2 + mu_z^2).
    Returns the selected state and {state: (mu vector, oscillator strength)}.
    """
    components = {'isotropic': [0, 1, 2], 'chain': [0], 'perp': [1, 2]}[polarization]
    calc = grad_calc
    coords = cell.atom_coords()
    mom_ref, guess = None, None
    if align_init:
        ref = _alignment_reference(coords, calc)
        mom_ref, guess = (ref.mo_coeff, ref.mo_occ), ref.make_rdm1()
    cell0 = _make_cell(calc.spec, coords)
    kmf, orbs, _ = scf_with_active_space_check(cell0, calc, mom_ref, guess, label='tdm')
    td = embedded_mrsf(kmf, orbs, calc)

    r_ao = cell0.intor('int1e_r')
    c = td.mo_coeff
    result = {}
    for s, root in zip(calc.state_list, calc.roots):
        if root == 0:
            continue
        mu = np.einsum('xij,ji->x', r_ao, c @ td.trans_rdm1(0, root) @ c.T)
        result[s] = (mu, 2.0 / 3.0 * (td.e[root] - td.e[0]) * mu @ mu)

    best = max(result, key=lambda s: np.sum(result[s][0][components]**2))
    for s, (mu, f) in result.items():
        print(f'{s:>4s}  mu = ({mu[0]:+.6f}, {mu[1]:+.6f}, {mu[2]:+.6f})  f = {f:.6f}'
              + ('  <-- selected' if s == best else ''))
    return best, result


# ----------------------------------------------------------------------------
# Output
# ----------------------------------------------------------------------------

def save_trajectory_xyz(trajectory, filename, symbols):
    with open(filename, 'w') as f:
        for frame in trajectory:
            f.write(f"{len(frame['coords'])}\n")
            f.write(f"Step {frame['step']}, state={frame['elec_state']}, "
                    f"E_total={frame['total_energy']:.6f}, T={frame['temperature_1d']:.1f}K\n")
            for s, (x, y, z) in zip(symbols, frame['coords']):
                f.write(f'{s:2s} {x:12.6f} {y:12.6f} {z:12.6f}\n')


def save_trajectory_data(trajectory, filename):
    with open(filename, 'w') as f:
        f.write(f"# {'Step':>6s} {'Time(fs)':>10s} {'State':>5s} {'Pot_E(Ha)':>15s} "
                f"{'Kin_E(Ha)':>15s} {'Tot_E(Ha)':>15s} {'Temp(K)':>12s}\n")
        for fr in trajectory:
            f.write(f"{fr['step']:8d} {fr['time']:10.2f} {fr['elec_state']:>5s} "
                    f"{fr['potential_energy']:15.8f} {fr['kinetic_energy']:15.8f} "
                    f"{fr['total_energy']:15.8f} {fr['temperature_1d']:12.2f}\n")
