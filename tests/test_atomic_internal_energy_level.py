#***************************************************************************************************
# Copyright 2026 National Technology & Engineering Solutions of Sandia, LLC (NTESS).
# Under the terms of Contract DE-NA0003525 with NTESS, the U.S. Government retains certain rights
# in this software.
# Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except
# in compliance with the License. You may obtain a copy of the License at
# http://www.apache.org/licenses/LICENSE-2.0 or in the LICENSE.md file in the root IonSim directory.
#***************************************************************************************************
import unittest
import warnings
import dataclasses

import numpy as np
import sympy
from sympy.physics.wigner import wigner_3j, wigner_6j
import scipy.constants as const

from ionsim.degree_of_freedom import AtomicStructure
from ionsim.basis import StandardBasis 
from ionsim.atomic_internal_energy_level import (
    compute_dipole_amplitude, reduced_dipole_matrix_element, reduced_quadrupole_matrix_element, LSFineLevel, LSHyperfineLevel, LSBackGoudsmitLevel, LSPaschenBackLevel,
    J1L2HyperfineLevel, electric_multipole_order, reduced_matrix_element_sign, _uncoupled_components,
)
from ionsim.lindbladian import DissipatorSpontaneousEmission 
from ionsim.ionsim_error import IonSimError


def _half_integers(x):
    return np.arange(-x, x + 1)


def _rational(x):
    return sympy.Rational(x).limit_denominator(2)

"""Tests for quantum-number level specification, |mJ, mI> (Back-Goudsmit) levels, and dipole amplitudes."""

class TestQuantumNumberSpecification(unittest.TestCase):
    """from_species(quantum_numbers=...) with the 87Rb, 40Ca+ and 171Yb+ configs."""

    def setUp(self):
        self.qns = [
            {'n': 5, 'l': 0, 's': 0.5, 'j': 1/2, 'f': 1, 'mf': 0},
            {'n': 5, 'l': 0, 's': 0.5, 'j': 1/2, 'f': 2, 'mf': 0},
            {'n': 6, 'l': 1, 's': 0.5, 'j': 3/2, 'f': 3, 'mf': -1},
            {'n': 53, 'l': 0, 's': 0.5, 'j': 1/2, 'mj': 1/2, 'mi': 1/2},
            {'n': 53, 'l': 0, 's': 0.5, 'j': 1/2, 'mj': -1/2, 'mi': 1/2},
        ]
        self.B = 13.6 # Gauss 
        self.atom = AtomicStructure.from_species(species='87Rb', term_symbols=['S1/2', '6 P3/2', '53 S1/2'],
                                                 quantum_numbers=self.qns, magnetic_field=self.B)

    def test_level_types_and_order(self):
        types = [type(level) for level in self.atom.energy_levels]
        self.assertEqual(types, [LSHyperfineLevel] * 3 + [LSBackGoudsmitLevel] * 2)
        names = [level.name for level in self.atom.energy_levels]
        self.assertEqual(names, ['S1/2,1,0', 'S1/2,2,0', '6 P3/2,3,-1', '53 S1/2,1/2,1/2', '53 S1/2,-1/2,1/2'])

    def test_clock_state_quadratic_zeeman(self):
        """5S1/2 |F=1,0> and |F=2,0> shift by -/+ K B^2 / 2, with K = 575.15 Hz/G^2 (Steck)."""
        shift_f1 = self.atom.energy_levels[0].external_energy_shift / (2 * np.pi)
        shift_f2 = self.atom.energy_levels[1].external_energy_shift / (2 * np.pi)
        expected = 575.15 * (self.B)**2 / 2
        self.assertAlmostEqual(shift_f2, expected, delta=0.01 * expected)
        self.assertAlmostEqual(shift_f1, -expected, delta=0.01 * expected)

    def test_minimal_dicts_and_string_fractions(self):
        atom = AtomicStructure.from_species(species='87Rb',
                                            quantum_numbers=[{'n': 53, 'mj': '-1/2', 'mi': '3/2'},
                                                             {'n': 5, 'l': 0, 'f': 2, 'mf': -2}],
                                            magnetic_field=1.)
        self.assertEqual([level.name for level in atom.energy_levels], ['53 S1/2,-1/2,3/2', 'S1/2,2,-2'])

    def test_invalid_inputs_raise(self):
        bad_calls = [
            dict(quantum_numbers=[{'l': 0, 'j': 0.5, 'f': 1, 'mf': 0}]),                        # ambiguous: 5S vs 53S
            dict(quantum_numbers=[{'n': 5, 'l': 0, 'f': 3, 'mf': 0}]),                           # F out of range
            dict(quantum_numbers=[{'n': 5, 'l': 0, 'f': 1, 'mf': 2}]),                           # |mF| > F
            dict(quantum_numbers=[{'n': 53, 'mj': 0.5, 'mi': 0.5}]),                             # |mJ, mI> at zero field
            dict(quantum_numbers=[{'n': 53, 'mj': 0.5, 'mi': 0.5, 'f': 1}], magnetic_field=1.),  # mixed basis
            dict(quantum_numbers=[{'n': 53, 'mj': 0.5, 'mi': 2.5}], magnetic_field=1.),          # |mI| > I
            dict(quantum_numbers=[{'n': 7, 'f': 1, 'mf': 0}]),                                   # no matching manifold
            dict(quantum_numbers=[{'n': 5, 'l': 0, 'f': 1, 'mF': 0}]),                           # unknown key
            dict(quantum_numbers=[{'n': 5, 'l': 0, 'f': 1, 'mf': 0}] * 2),                       # duplicate level
            dict(quantum_numbers=[{'n': 53, 'ml': 0, 'ms': 0.5, 'mi': 0.5}], magnetic_field=1.), # Paschen-Back
            dict(quantum_numbers=[{'n': 53, 'mj': 0.5, 'mi': 0.5}], magnetic_field=1.,
                 approximation='weak field'),                                                     # |mJ, mI> needs exact solver
            dict(term_symbols=['S1/2'], level_names=['S1/2,1,0'], quantum_numbers=[{'f': 1, 'mf': 0}]),
            dict(term_symbols=['S1/2'], level_names=['S1/2,3,0']),                                  # unknown level name
            dict(term_symbols=['S9/2']),                                                            # unknown manifold
            dict(term_symbols=['S1/2'], level_aliases=['a']),                                       # aliases need a level list
        ]
        for kwargs in bad_calls:
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(IonSimError):
                    AtomicStructure.from_species(species='87Rb', **kwargs)

    def test_low_overlap_warning(self):
        """|mJ, mI> labels at a weak field are nominal and should warn."""
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            AtomicStructure.from_species(species='87Rb', quantum_numbers=[{'n': 53, 'mj': -0.5, 'mi': 0.5}],
                                         magnetic_field=0.01)
        self.assertTrue(any('overlap' in str(w.message) for w in caught))

    def test_level_names_path(self):
        atom = AtomicStructure.from_species(species='87Rb', term_symbols=['S1/2', '6 P3/2', '53 S1/2'],
                                            level_names=['S1/2,1,0', 'S1/2,2,0', '6 P3/2,3,-1', '53 S1/2,1,0'],
                                            magnetic_field=0.01)
        self.assertEqual([level.name for level in atom.energy_levels],
                         ['S1/2,1,0', 'S1/2,2,0', '6 P3/2,3,-1', '53 S1/2,1,0'])

    def test_whole_manifolds(self):
        """No level filter: every sublevel of the selected manifolds (8 for 5S, 16 for 6P3/2)."""
        atom = AtomicStructure.from_species(species='87Rb', term_symbols=['S1/2', '6 P3/2'], magnetic_field=1.)
        self.assertEqual(len(atom.energy_levels), 24)

    def test_zero_nuclear_spin_at_nonzero_field(self):
        """40Ca+ (I = 0) previously hit a division by zero in the solver's lande_gi."""
        atom = AtomicStructure.from_species(species='40Ca+', quantum_numbers=[{'n': 4, 'l': 0, 'mj': 0.5},
                                                                              {'n': 4, 'l': 0, 'mj': -0.5}],
                                            magnetic_field=1.)
        up, down = atom.energy_levels
        self.assertIsInstance(up, LSFineLevel)
        splitting = (up.energy - down.energy) / (2 * np.pi)
        gs = np.abs(const.physical_constants['electron g factor'][0])  # electron spin g factor. 
        MU_B_HZ_PER_GAUSS = 1.39962449e6  # Bohr magneton / h, Hz per gauss
        self.assertAlmostEqual(splitting, gs * MU_B_HZ_PER_GAUSS, places = 2) 

    def test_j1l2_gj_independent_of_field(self):
        """171Yb+ [3/2]1/2 gets the same computed gJ at zero and nonzero field."""
        levels = [AtomicStructure.from_species(species='171Yb+', term_symbols=['[3/2]1/2'], magnetic_field=b).energy_levels[0]
                  for b in (0., 1.)]
        self.assertIsNotNone(levels[0].gj)
        self.assertAlmostEqual(levels[0].gj, levels[1].gj, places=12)


class TestFieldMixedEigenstates(unittest.TestCase):
    """Levels built at nonzero magnetic field carry their true eigenstates (eigenstate_components), used by dipole amplitudes."""

    def test_second_order_couplings_at_intermediate_field(self):
        """171Yb 1S0 -> 3P1 -> 1S0 at 518 G, 5 GHz below F = 1/2: the light shifts and Raman couplings sum_e a_e a'_e / Delta_e equal the
            resolvent of the 3P1 hyperfine + Zeeman matrix in the |mJ, mI> basis. Pure |F, mF> states are off by 5% of the largest one.

            1S0 has J = 0, so light with component q takes |mI> to |mJ = q, mI>, with amplitude 1/sqrt(3) for every q. """
        B = 518.
        atom = AtomicStructure.from_species(species='171Yb', term_symbols=['S0', 'P1'], magnetic_field=B)
        ground = {level.mf: level for level in atom.energy_levels if level.term_symbol == 'S0'}
        excited = [level for level in atom.energy_levels if level.term_symbol == 'P1']
        A, centroid = excited[0].hyperfine_A, excited[0].fine_energy
        laser_energy = centroid - A - 2 * np.pi * 5e9

        # Direct construction, independent of ZeemanHyperfineSolver; basis |mJ, mI> with mJ = 1, 0, -1 and mI = 1/2, -1/2
        Jz, Jp = np.diag([1., 0., -1.]), np.sqrt(2) * np.diag([1., 1.], 1)
        Iz, Ip = np.diag([0.5, -0.5]), np.array([[0., 1.], [0., 0.]])
        gJ, gI = 1.5 + 0.5 * 0.0023193, -0.4919 / 0.5 * const.m_e / const.m_p  # gJ = gL/2 + gS/2
        mu_B = 2 * np.pi * const.value('Bohr magneton in Hz/T') * 1e-4  # rad/s per gauss
        H = (A * (np.kron(Jz, Iz) + 0.5 * (np.kron(Jp, Ip.T) + np.kron(Jp.T, Ip)))
             + mu_B * B * (gJ * np.kron(Jz, np.eye(2)) + gI * np.kron(np.eye(3), Iz)))
        expected = np.linalg.inv((laser_energy - centroid) * np.eye(6) - H) / 3.

        amplitudes = np.array([[compute_dipole_amplitude(ground[mi], level, q) for q in (1, 0, -1) for mi in (0.5, -0.5)] for level in excited])
        detunings = np.array([laser_energy - level.energy for level in excited])
        couplings = amplitudes.T @ np.diag(1. / detunings) @ amplitudes
        np.testing.assert_allclose(couplings, expected, rtol=0., atol=1e-3 * np.max(np.abs(expected)))

    def test_low_field_limit(self):
        """At very low field the eigenstates, signs included, are those of the pure |F, mF> levels (LS and j1l2 coupling)."""
        for species, term_symbol in (('87Rb', 'P3/2'), ('171Yb+', '[3/2]1/2')):
            for level in AtomicStructure.from_species(species=species, term_symbols=[term_symbol], magnetic_field=1e-3).energy_levels:
                pure = {(mj, mi): float(c) for mj, mi, c in _uncoupled_components(dataclasses.replace(level, eigenstate_components=None))}
                for mj, mi, amplitude in level.eigenstate_components:
                    self.assertAlmostEqual(amplitude, pure.get((_rational(mj), _rational(mi)), 0.), places=3, msg=level.name)

    def test_labels_of_one_eigenstate(self):
        """|F, mF> and |mJ, mI> labels can name one eigenstate: they give the same level, and asking for both raises."""
        options = {'species': '171Yb+', 'term_symbols': ['S1/2'], 'magnetic_field': 10000.}
        by_f, by_mj_mi = {'f': 1, 'mf': 0}, {'mj': 0.5, 'mi': -0.5}
        level, same = (AtomicStructure.from_species(quantum_numbers=[label], **options).energy_levels[0] for label in (by_f, by_mj_mi))
        self.assertAlmostEqual(level.energy, same.energy, delta=2 * np.pi * 10.)
        np.testing.assert_allclose(level.eigenstate_components, same.eigenstate_components, atol=1e-12)
        with self.assertRaisesRegex(IonSimError, 'same eigenstate'):
            AtomicStructure.from_species(quantum_numbers=[by_f, by_mj_mi], **options)


class TestDipoleAmplitude(unittest.TestCase):
    """compute_dipole_amplitude against Steck's conventions (Rb87 D1 and D2)."""

    I = 1.5
    J = 0.5

    def _hf(self, j, f, mf, term_symbol='S1/2', l=0):
        return LSHyperfineLevel(n=5, j=j, term_symbol=term_symbol, fine_energy=0., hyperfine_A=0.,
                                l=l, s=0.5, i=self.I, f=f, mf=mf)

    def _bg(self, j, mj, mi, term_symbol='S1/2', l=0):
        return LSBackGoudsmitLevel(n=5, j=j, term_symbol=term_symbol, fine_energy=0., hyperfine_A=0.,
                                   l=l, s=0.5, i=self.I, mj=mj, mi=mi)

    def _f_range(self, j):
        return np.arange(abs(j - self.I), j + self.I + 1)

    def _steck_closed_form(self, f, mf, jp, fp, mfp, q):
        """Steck Eqs. 35-36: <F mF| e r_q |F' mF'> (3j x 6j, with the (2F'+1) prefactor), Steck's q = mF - mF'."""
        f, mf, jp, fp, mfp = map(_rational, (f, mf, jp, fp, mfp))
        j, i = _rational(self.J), _rational(self.I)
        three_j = (-1)**(fp - 1 + mf) * sympy.sqrt(2*f + 1) * wigner_3j(fp, 1, f, mfp, q, -mf)
        six_j = (-1)**(fp + j + 1 + i) * sympy.sqrt((2*fp + 1) * (2*j + 1)) * wigner_6j(j, jp, 1, fp, f, i)
        return float(three_j * six_j)

    def test_matches_steck_closed_form(self):
        for jp, term_symbol in ((0.5, 'P1/2'), (1.5, 'P3/2')):
            for f in self._f_range(self.J):
                for mf in _half_integers(f):
                    for fp in self._f_range(jp):
                        for mfp in _half_integers(fp):
                            for q in (-1, 0, 1):
                                with self.subTest(jp=jp, f=f, mf=mf, fp=fp, mfp=mfp, q=q):
                                    amplitude = compute_dipole_amplitude(self._hf(self.J, f, mf),
                                                                         self._hf(jp, fp, mfp, term_symbol, 1), q)
                                    # IonSim's q = m_e - m_g: <e| r_q |g> = (-1)^q <g| r_{-q} |e>_Steck
                                    self.assertAlmostEqual(amplitude,
                                                           (-1)**q * self._steck_closed_form(f, mf, jp, fp, mfp, -q), places=12)

    def test_sum_rule_all_bases(self):
        """Total strength out of every ground sublevel is 1, for |F,mF>, |mJ,mI>, and mixed pairs."""
        for jp, term_symbol in ((0.5, 'P1/2'), (1.5, 'P3/2')):
            excited_hf = [self._hf(jp, fp, mfp, term_symbol, 1) for fp in self._f_range(jp) for mfp in _half_integers(fp)]
            excited_bg = [self._bg(jp, mjp, mip, term_symbol, 1) for mjp in _half_integers(jp) for mip in _half_integers(self.I)]
            ground_hf = [self._hf(self.J, f, mf) for f in self._f_range(self.J) for mf in _half_integers(f)]
            ground_bg = [self._bg(self.J, mj, mi) for mj in _half_integers(self.J) for mi in _half_integers(self.I)]
            for label, grounds, excited in (('hf-hf', ground_hf, excited_hf), ('bg-bg', ground_bg, excited_bg),
                                            ('hf-bg', ground_hf, excited_bg), ('bg-hf', ground_bg, excited_hf)):
                for ground in grounds:
                    with self.subTest(jp=jp, basis=label, ground=ground.name):
                        total = sum(compute_dipole_amplitude(ground, e, q)**2 for e in excited for q in (-1, 0, 1))
                        self.assertAlmostEqual(total, 1.0, places=10)

    def test_d2_cycling_transition(self):
        amplitude = compute_dipole_amplitude(self._hf(self.J, 2, 2), self._hf(1.5, 3, 3, 'P3/2', 1), 1)   # sigma+
        self.assertAlmostEqual(amplitude**2, 0.5, places=12)

    def test_fine_structure_levels(self):
        ground = LSFineLevel(n=5, j=0.5, term_symbol='S1/2', fine_energy=0., hyperfine_A=0., l=0, s=0.5, mj=0.5)
        excited = LSFineLevel(n=5, j=1.5, term_symbol='P3/2', fine_energy=0., hyperfine_A=0., l=1, s=0.5, mj=1.5)
        self.assertAlmostEqual(compute_dipole_amplitude(ground, excited, 1)**2, 0.5, places=12)   # sigma+

    def test_j1l2_uses_level_j(self):
        """171Yb+ [3/2]1/2 has J = 1/2; the old code used k + s2. S1/2 -> [3/2]1/2 sum rule must be 1."""
        ground = [LSHyperfineLevel(n=6, j=0.5, term_symbol='S1/2', fine_energy=0., hyperfine_A=0., l=0, s=0.5,
                                   i=0.5, f=f, mf=mf) for f in (0, 1) for mf in _half_integers(f)]
        excited = [J1L2HyperfineLevel(n=4, j=0.5, term_symbol='[3/2]1/2', fine_energy=0., hyperfine_A=0., j1=3.5,
                                      l2=2., k=1.5, s2=1., i=0.5, f=fp, mf=mfp, gj=1.)
                   for fp in (0, 1) for mfp in _half_integers(fp)]
        for g in ground:
            with self.subTest(ground=g.name):
                total = sum(compute_dipole_amplitude(g, e, q)**2 for e in excited for q in (-1, 0, 1))
                self.assertAlmostEqual(total, 1.0, places=10)

    def test_paschen_back_level_raises(self):
        pb = LSPaschenBackLevel(n=5, j=0.5, term_symbol='S1/2', fine_energy=0., hyperfine_A=0., l=0, s=0.5,
                                i=self.I, mi=0.5, ml=0, ms=0.5)
        with self.assertRaises(IonSimError):
            compute_dipole_amplitude(pb, self._hf(1.5, 3, 3, 'P3/2', 1), 1)

class TestDecayChannels(unittest.TestCase):

    def test_coherent_channels_reproduce_decay_rates(self):
        atom = AtomicStructure.from_species(species='171Yb+', term_symbols=['S1/2', 'P1/2', 'P3/2'])
        basis = StandardBasis([atom])
        ground = [l for l in atom.energy_levels if l.term_symbol == 'S1/2']
        excited = [l for l in atom.energy_levels if l.term_symbol != 'S1/2']
        def total(dissipator):
            return sum(op.static_matrix.toarray().conj().T @ op.static_matrix.toarray() for op in dissipator.operators)
        secular = DissipatorSpontaneousEmission.from_atomic_structure_data(basis, ground, excited)
        coherent = DissipatorSpontaneousEmission.from_atomic_structure_data(basis, ground, excited, coherent_channels=True)
        self.assertEqual(len(coherent.operators), 3)  # q = -1, 0, +1 into S1/2
        np.testing.assert_allclose(np.diag(total(coherent)), np.diag(total(secular)), rtol=1e-12)
        # complete ground manifold: the channels are orthogonal on the excited states
        T = total(coherent)
        np.testing.assert_allclose(T - np.diag(np.diag(T)), 0., atol=1e-9 * np.max(np.abs(T)))

    def test_derived_reduced_dipole_elements(self):
        """ Without tabulated values, <S1/2||er||P_J> follows from lifetime and branching ratio (Steck Eq. 38); E2 decays
            are not derived, and tabulated values take precedence. """
        atom = AtomicStructure.from_species(species='171Yb+', term_symbols=['S1/2', 'P1/2', 'D3/2'])
        manifold = {}
        for level in atom.energy_levels:
            manifold.setdefault(level.term_symbol, level)
        for lower in ('S1/2', 'D3/2'):
            g, e = manifold[lower], manifold['P1/2']
            reduced = reduced_dipole_matrix_element(g, e) * const.e * const.value('Bohr radius')
            omega_0 = e.fine_energy - g.fine_energy
            rate = omega_0**3 / (3. * np.pi * const.epsilon_0 * const.hbar * const.c**3) * (2. * g.j + 1.) / (2. * e.j + 1.) * reduced**2
            self.assertAlmostEqual(rate * e.lifetime / e.branching_ratios[lower], 1., places=10)
            self.assertGreater(reduced, 0.)
        self.assertIsNone(reduced_dipole_matrix_element(manifold['S1/2'], manifold['D3/2']))
        tabulated = dataclasses.replace(manifold['P1/2'], reduced_dipole_matrix_elements={'S1/2': 1.234})
        self.assertEqual(reduced_dipole_matrix_element(manifold['S1/2'], tabulated), 1.234)

    def test_derived_reduced_quadrupole_elements(self):
        """ Without tabulated values, <S1/2||e r^2 C^(2)||D_J> (Steck convention) follows from the D lifetime:
            Gamma = omega^5 / (60 pi eps0 hbar c^5) (2J + 1)/(2J' + 1) |<J||Q||J'>|^2. E1 pairs and fine-structure pairs of one term are not derived as E2,
            tabulated values take precedence, and a value stored on the lower manifold is an error. """
        atom = AtomicStructure.from_species(species='40Ca+', term_symbols=['S1/2', 'D3/2', 'D5/2'])
        manifold = {}
        for level in atom.energy_levels:
            manifold.setdefault(level.term_symbol, level)
        g = manifold['S1/2']
        for upper in ('D3/2', 'D5/2'):
            e = manifold[upper]
            reduced = reduced_quadrupole_matrix_element(g, e) * const.e * const.value('Bohr radius')**2
            omega_0 = e.fine_energy - g.fine_energy
            rate = omega_0**5 / (60. * np.pi * const.epsilon_0 * const.hbar * const.c**5) * (2. * g.j + 1.) / (2. * e.j + 1.) * reduced**2
            self.assertAlmostEqual(rate * e.lifetime, 1., places=10)
            self.assertIsNone(reduced_dipole_matrix_element(g, e))
        self.assertIsNone(reduced_quadrupole_matrix_element(manifold['D3/2'], manifold['D5/2']))  # same term: M1, not E2
        yb = AtomicStructure.from_species(species='171Yb+', term_symbols=['S1/2', 'P1/2'])
        self.assertIsNone(reduced_quadrupole_matrix_element(*[next(l for l in yb.energy_levels if l.term_symbol == t) for t in ('S1/2', 'P1/2')]))
        tabulated = dataclasses.replace(manifold['D5/2'], reduced_quadrupole_matrix_elements={'S1/2': 6.5})
        self.assertEqual(reduced_quadrupole_matrix_element(g, tabulated), 6.5)
        with self.assertRaises(IonSimError):
            reduced_quadrupole_matrix_element(dataclasses.replace(g, reduced_quadrupole_matrix_elements={'D5/2': 6.5}), manifold['D5/2'])



class TestParityAndMultipoleOrder(unittest.TestCase):

    def setUp(self):
        atom = AtomicStructure.from_species(species='171Yb+', term_symbols=['S1/2', 'P1/2', 'D3/2', '[3/2]1/2'])
        self.levels = {}
        for level in atom.energy_levels:
            self.levels.setdefault(level.term_symbol, level)

    def test_parity_of_each_level_class(self):
        """ Every LS-coupled class reports (-1)^L; j1l2-coupled levels have no parity. """
        common = dict(n=5, fine_energy=0., hyperfine_A=0., s=0.5)
        for l, term_symbol, parity in ((0, 'S1/2', 1), (1, 'P1/2', -1)):
            levels = [LSFineLevel(j=0.5, term_symbol=term_symbol, l=l, mj=0.5, **common),
                      LSHyperfineLevel(j=0.5, term_symbol=term_symbol, l=l, i=0.5, f=1, mf=0, **common),
                      LSBackGoudsmitLevel(j=0.5, term_symbol=term_symbol, l=l, i=0.5, mj=0.5, mi=0.5, **common),
                      LSPaschenBackLevel(j=0.5, term_symbol=term_symbol, l=l, i=0.5, mi=0.5, ml=0, ms=0.5, **common)]
            for level in levels:
                with self.subTest(cls=type(level).__name__, l=l):
                    self.assertEqual(level.parity, parity)
        self.assertIsNone(self.levels['[3/2]1/2'].parity)

    def test_parity_and_multipole_order(self):
        S, P, D, j1l2 = (self.levels[t] for t in ('S1/2', 'P1/2', 'D3/2', '[3/2]1/2'))
        self.assertEqual([S.parity, P.parity, D.parity, j1l2.parity], [1, -1, 1, None])
        self.assertEqual(electric_multipole_order(S, P), 1)
        self.assertEqual(electric_multipole_order(S, D), 2)
        self.assertIsNone(electric_multipole_order(D, j1l2))

    def test_sign_propagates_misplaced_reduced_element(self):
        """ A reduced element stored on the lower manifold is a config error; the sign lookup reports it. """
        S = dataclasses.replace(self.levels['S1/2'], reduced_dipole_matrix_elements={'P1/2': 1.})
        with self.assertRaises(IonSimError):
            reduced_matrix_element_sign(S, self.levels['P1/2'], 1)


if __name__ == '__main__':
    unittest.main()
