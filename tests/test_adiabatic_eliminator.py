#***************************************************************************************************
# Copyright 2026 National Technology & Engineering Solutions of Sandia, LLC (NTESS).
# Under the terms of Contract DE-NA0003525 with NTESS, the U.S. Government retains certain rights
# in this software.
# Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except
# in compliance with the License. You may obtain a copy of the License at
# http://www.apache.org/licenses/LICENSE-2.0 or in the LICENSE.md file in the root IonSim directory.
#***************************************************************************************************

import dataclasses
import unittest

import numpy as np
from scipy import constants as const
from scipy.linalg import expm

from ionsim.adiabatic_eliminator import AdiabaticEliminator
from ionsim.atomic_internal_energy_level import reduced_dipole_matrix_element
from ionsim.basis import StandardBasis
from ionsim.degree_of_freedom import AtomicStructure
from ionsim.hamiltonian import Hamiltonian
from ionsim.laser import Laser
from ionsim.polarization import LinearPolarization, CircularPolarization
from ionsim.lindbladian import Dissipator, DissipatorSpontaneousEmission, Lindbladian
from ionsim.operators import CouplingOperator, EnergyShiftOperator
from ionsim.ionsim_error import IonSimError

TPI = 2. * np.pi
X, Y, Z = np.eye(3)

def light_shift_vector(effective_model):
    """ The light shift (rad/s) of each reduced state, read from the light-shift operator. """
    return np.real(effective_model.light_shifts.static_vector)


def evolve(lindbladian, rho0, times):
    """ Density matrices at the given times, from the vectorized master equation. """
    ode_options = {'ode_solver': 'zvode', 'rtol': 1e-7, 'atol': 1e-10}
    basis = lindbladian.basis
    _, vectors = lindbladian.evolve_supervector(basis.compute_supervector_from_density_matrix(rho0), times[-1], times, **ode_options)
    return [basis.compute_density_matrix_from_supervector(vector) for vector in vectors]


class TestLambdaSystem(unittest.TestCase):
    """ Hand-built Lambda system: two kept S1/2 clock states and one eliminated P1/2 sublevel of 171Yb+. """

    def setUp(self):
        self.atom = AtomicStructure.from_species(species='171Yb+', term_symbols=['S1/2', 'P1/2'],
                                                 level_names=['S1/2,0,0', 'S1/2,1,0', 'P1/2,1,1'])
        self.g0, self.g1, self.e = self.atom.energy_levels
        self.basis = StandardBasis([self.atom])
        self.E = [state.energy for state in self.basis.states]
        self.frame = [-energy for energy in self.E]
        self.Delta, self.delta = TPI * 1e9, TPI * 2e6            # single-photon detuning (blue), two-photon detuning
        self.Omega1, self.Omega2 = TPI * 20e6, TPI * 30e6 * np.exp(0.7j)  # Rabi frequencies; couplings are Omega/2
        # Laser frequencies: |g0> -> |e> at Delta, |g1> -> |e> at Delta + delta
        self.omega1 = self.E[2] - self.E[0] + self.Delta
        self.omega2 = self.E[2] - self.E[1] + self.Delta + self.delta

    def coupling_operator(self, lower, rabi, frequency, upper=2):
        """ (Omega/2) e^{-i w t} |upper><lower| + h.c.: the stored element h e^{-i R t} |upper><lower| with R = w (the
            Hamiltonian adds the Hermitian conjugate), for any order of the two states in the basis. """
        matrix = np.zeros((3, 3), dtype=complex)
        matrix[upper, lower] = rabi / 2.
        return CouplingOperator.from_matrix(self.basis, matrix, frequency)

    def hamiltonian(self, frame):
        return Hamiltonian(self.basis, [self.coupling_operator(0, self.Omega1, self.omega1),
                                        self.coupling_operator(1, self.Omega2, self.omega2)], frame)

    def dissipator(self, frame):
        return DissipatorSpontaneousEmission.from_atomic_structure_data(self.basis, [self.g0, self.g1], [self.e], frame,
                                                                        coherent_channels=True)

    def two_tone_hamiltonian(self, beat):
        """ Two lasers on |g0> -> |e>, at omega1 and omega1 + beat. """
        return Hamiltonian(self.basis, [self.coupling_operator(0, self.Omega1, self.omega1),
                                        self.coupling_operator(0, self.Omega1, self.omega1 + beat)], self.frame)

    def test_effective_hamiltonian(self):
        """ Light shifts |Omega|^2/(4 Delta) (positive for blue detuning) and the two-photon coupling
            conj(Omega_1) Omega_2 / 8 (1/Delta_1 + 1/Delta_2) oscillating at the two-photon detuning; the same physical
            operator in the lab frame; and terms among kept states passed through unchanged. """
        effective_model = self.hamiltonian(self.frame).adiabatically_eliminate([self.e])
        self.assertEqual([s.name for s in effective_model.reduced_basis.states], ['S1/2,0,0', 'S1/2,1,0'])
        Delta1, Delta2 = self.Delta, self.Delta + self.delta
        np.testing.assert_allclose(light_shift_vector(effective_model), [abs(self.Omega1)**2 / (4 * Delta1), abs(self.Omega2)**2 / (4 * Delta2)], rtol=1e-10)
        expected = np.conj(self.Omega1) * self.Omega2 / 8. * (1. / Delta1 + 1. / Delta2)
        for t in (0., 1.3e-7, 4.1e-7):
            H = np.asarray(effective_model.effective_hamiltonian.get_matrix(t))
            # <g0|H|g1> = <g0|H|e><e|H|g1> / Delta oscillates at the two-photon detuning (the rates are differences of
            # optical frequencies, so the phase is accurate to ~1e-7 at these times)
            np.testing.assert_allclose(H[0, 1], expected * np.exp(-1j * self.delta * t), rtol=1e-6)
            full = np.asarray(self.hamiltonian(self.frame).get_matrix(t))
            np.testing.assert_allclose(H[0, 1], full[0, 2] * full[2, 1] / 2. * (1. / Delta1 + 1. / Delta2), rtol=1e-6)
            np.testing.assert_allclose(H, H.conj().T, atol=1e-6)
        # (relative 1e-9: the detunings are differences of ~5e15 rad/s optical frequencies, accurate to ~1 rad/s)
        self.assertAlmostEqual(effective_model.max_perturbation_ratio / (abs(self.Omega2) / 2. / Delta2), 1., delta=1e-9)
        self.assertEqual(effective_model.effective_dissipator, None)

        # Frame independence: the rotating frame f = -E is the lab frame transformed by U = exp(i diag(E) t).
        lab = AdiabaticEliminator(self.hamiltonian([0.] * 3), [self.e])
        np.testing.assert_allclose(light_shift_vector(lab), light_shift_vector(effective_model), rtol=1e-9)
        t = 2.7e-7
        U = np.diag(np.exp(1j * np.array(self.E[:2]) * t))
        H_lab = U @ np.asarray(lab.effective_hamiltonian.get_matrix(t)) @ U.conj().T
        np.testing.assert_allclose(H_lab[0, 1], np.asarray(effective_model.effective_hamiltonian.get_matrix(t))[0, 1], rtol=1e-6)

        # Terms among kept states are passed through unchanged: static and modulated energy shifts, and couplings
        # (modulated, stored in either direction). With a negligible drive to |e>, H_eff is the kept block of H.
        shift = lambda t: np.cos(TPI * 3e5 * t)
        drive = lambda t: np.exp(1j * TPI * 1e5 * t)
        g0_g1 = np.zeros((3, 3), dtype=complex); g0_g1[0, 1] = TPI * 1e5 * np.exp(0.3j)   # stored as |g0><g1|
        g1_g0 = np.zeros((3, 3), dtype=complex); g1_g0[1, 0] = TPI * 2e5                   # stored as |g1><g0|
        H = Hamiltonian(self.basis, [self.coupling_operator(0, TPI * 1., self.omega1),     # negligible P-Q drive
                                     EnergyShiftOperator.from_vector(self.basis, [TPI * 1e4, -TPI * 2e4, TPI * 5e3]),
                                     EnergyShiftOperator.from_vector(self.basis, [TPI * 3e4, 0., 0.], modulation_function=shift),
                                     CouplingOperator.from_matrix(self.basis, g0_g1, TPI * 7e5, modulation_function=drive),
                                     CouplingOperator.from_matrix(self.basis, g1_g0, -TPI * 4e5)], self.frame)
        passthrough = AdiabaticEliminator(H, [self.e])
        self.assertLess(passthrough.max_perturbation_ratio, 1e-8)
        for t in (0., 1.7e-7, 3.9e-6):
            np.testing.assert_allclose(np.asarray(passthrough.effective_hamiltonian.get_matrix(t)), np.asarray(H.get_matrix(t))[:2, :2],
                                       rtol=0., atol=1e-6)

    def test_oscillating_shifts(self):
        """ Two lasers on |g0> -> |e> give a diagonal beat term a e^{-iwt} + c.c. with |a| ~ |Omega1|^2 / (4 Delta)
            = 2 pi 100 kHz. By default it is time-averaged only if its phase excursion 2|a| / w is below validity_threshold;
            False keeps it as a modulated energy shift; forcing the average of a large one warns. """
        beat = TPI * 5e6                                                        # epsilon ~ 0.04
        H_fast = self.two_tone_hamiltonian(beat)
        averaged = AdiabaticEliminator(H_fast, [self.e])
        self.assertEqual(averaged.modulated_shifts, [])
        self.assertEqual(len(averaged.averaged_out_shifts), 1)
        shift = averaged.averaged_out_shifts[0]
        amplitude, rate, epsilon = shift['amplitude'], shift['rate'], shift['epsilon']
        self.assertIs(shift['state'], averaged.reduced_basis.states[0])
        self.assertAlmostEqual(rate / beat, 1., places=6)  # rates are differences of optical frequencies
        self.assertAlmostEqual(epsilon, 2. * abs(amplitude) / rate, places=12)
        self.assertLess(epsilon, 0.1)
        # and it is the beat between the two drives, |O1|^2/(4 Delta) e^{-i beat t} + c.c. (for beat << Delta)
        self.assertAlmostEqual(abs(amplitude) / (abs(self.Omega1)**2 / (4. * self.Delta)), 1., delta=2. * beat / self.Delta)
        kept = AdiabaticEliminator(H_fast, [self.e], time_average_oscillating_shifts=False)
        self.assertEqual(kept.averaged_out_shifts, [])
        self.assertEqual(len(kept.modulated_shifts), 1)
        for t in (0., 3.3e-8, 1.1e-7):
            diag_averaged = np.real(np.asarray(averaged.effective_hamiltonian.get_matrix(t))[0, 0])
            diag_kept = np.real(np.asarray(kept.effective_hamiltonian.get_matrix(t))[0, 0])
            self.assertAlmostEqual((diag_kept - diag_averaged) / abs(amplitude), 2. * np.cos(rate * t - np.angle(amplitude)), places=6)

        H_slow = self.two_tone_hamiltonian(TPI * 1e6)                           # epsilon ~ 0.2
        slow = AdiabaticEliminator(H_slow, [self.e])
        self.assertEqual(slow.averaged_out_shifts, [])
        self.assertEqual(len(slow.modulated_shifts), 1)
        self.assertGreater(slow.modulated_shifts[0]['epsilon'], 0.1)
        loose = AdiabaticEliminator(H_slow, [self.e], validity_threshold=0.5)
        self.assertEqual(len(loose.averaged_out_shifts), 1)
        with self.assertWarnsRegex(UserWarning, 'time-averaged oscillating shift'):
            AdiabaticEliminator(H_slow, [self.e], time_average_oscillating_shifts=True)
        with self.assertRaises(IonSimError):
            AdiabaticEliminator(H_slow, [self.e], time_average_oscillating_shifts='drop')

    def test_rwa_cutoff(self):
        """ With each laser also driving the other leg, the effective Hamiltonian gains cross terms at about once and twice
            the ground splitting; rwa_rate_cutoff drops (and reports) the fast couplings, leaving the resonant Raman
            coupling, and time-averages the fast diagonal terms, as without the cutoff. """
        operators = [self.coupling_operator(0, self.Omega1, self.omega1), self.coupling_operator(1, self.Omega2, self.omega2),
                     self.coupling_operator(1, self.Omega1, self.omega1), self.coupling_operator(0, self.Omega2, self.omega2)]
        H = Hamiltonian(self.basis, operators, self.frame)
        full = AdiabaticEliminator(H, [self.e])
        cut = AdiabaticEliminator(H, [self.e], rwa_rate_cutoff=TPI * 1e9)
        self.assertEqual(full.dropped_fast_couplings, [])
        averaged = lambda model: [(term['state'].name, term['rate']) for term in model.averaged_out_shifts]
        self.assertEqual(len(cut.averaged_out_shifts), 2)
        self.assertEqual(averaged(cut), averaged(full))
        cut_keeping_shifts = AdiabaticEliminator(H, [self.e], rwa_rate_cutoff=TPI * 1e9, time_average_oscillating_shifts=False)
        self.assertEqual((averaged(cut_keeping_shifts), cut_keeping_shifts.modulated_shifts), (averaged(full), []))
        splitting = self.E[1] - self.E[0]
        fast_rates = sorted(abs(term['frame_shifted_rate']) for term in cut.dropped_fast_couplings)
        self.assertGreater(len(fast_rates), 0)
        for rate in fast_rates:
            self.assertTrue(abs(rate / splitting - 1.) < 0.01 or abs(rate / (2. * splitting) - 1.) < 0.01, rate / splitting)
        expected = np.conj(self.Omega1) * self.Omega2 / 8. * (1. / self.Delta + 1. / (self.Delta + self.delta))
        for t in (0., 2.1e-7):
            np.testing.assert_allclose(np.asarray(cut.effective_hamiltonian.get_matrix(t))[0, 1], expected * np.exp(-1j * self.delta * t), rtol=1e-6)
            self.assertGreater(abs(np.asarray(full.effective_hamiltonian.get_matrix(t))[0, 1] - expected * np.exp(-1j * self.delta * t)),
                               1e-3 * abs(expected))
        # light shifts now include the off-resonant leg of each laser: |O|^2/(4 Delta') with Delta' shifted by the splitting
        expected_shift_0 = abs(self.Omega1)**2 / (4 * self.Delta) + abs(self.Omega2)**2 / (4 * (self.Delta + self.delta - splitting))
        self.assertAlmostEqual(cut.light_shift_of_state(0) / expected_shift_0, 1., places=6)

    def test_effective_dissipator(self):
        """ Scattering amplitudes are grouped by photon frequency, which does not depend on the frame. On two-photon
            resonance, Rayleigh scattering of beam 1 on |g0> and Raman scattering of beam 2 from |g1> to |g0> emit at the
            same frequency and add coherently; the effective dissipator is the same in the lab and the rotating frame.
            Photons of two tones on one transition differ by the beat: keeping them as separate operators (the secular
            approximation) is valid only if the beat exceeds the scattering amplitudes. """
        omega2 = self.E[2] - self.E[1] + self.Delta  # two-photon resonance
        def model(frame):
            H = Hamiltonian(self.basis, [self.coupling_operator(0, self.Omega1, self.omega1),
                                         self.coupling_operator(1, self.Omega2, omega2)], frame)
            return AdiabaticEliminator(H, [self.e], self.dissipator(frame))
        E = np.array(self.E)
        lab, rotating = model([0.] * 3), model(self.frame)
        rho = np.array([[0.5, 0.5], [0.5, 0.5]], dtype=complex)
        def dissipator_action(effective_model, rho, t):
            result = np.zeros((2, 2), dtype=complex)
            for operator in effective_model.effective_dissipator.lindblad_operators:
                L = np.asarray(operator.get_matrix(t))
                result += L @ rho @ L.conj().T - 0.5 * (L.conj().T @ L @ rho + rho @ L.conj().T @ L)
            return result
        for t in (0., 3.7e-11, 1.3e-9):
            U = np.diag(np.exp(-1j * E[:2] * t))  # lab-frame states of the kept clock states
            lab_in_rotating_frame = U.conj().T @ dissipator_action(lab, U @ rho @ U.conj().T, t) @ U
            expected = dissipator_action(rotating, rho, t)
            np.testing.assert_allclose(lab_in_rotating_frame, expected, rtol=0., atol=1e-8 * np.abs(expected).max())
        for effective_model in (lab, rotating):
            same_photon = [operator for operator in effective_model.effective_dissipator.lindblad_operators
                           if abs(np.asarray(operator.get_matrix(0.))[0, 0]) > 0. and abs(np.asarray(operator.get_matrix(0.))[0, 1]) > 0.]
            self.assertEqual(len(same_photon), 1)  # <g0|L|g0> (beam 1) and <g0|L|g1> (beam 2) in one operator

        D = self.dissipator(self.frame)
        resolved = AdiabaticEliminator(self.two_tone_hamiltonian(TPI * 5e6), [self.e], D)
        self.assertLess(resolved.max_secular_ratio, 1e-3)
        with self.assertWarnsRegex(UserWarning, 'secular approximation'):
            unresolved = AdiabaticEliminator(self.two_tone_hamiltonian(TPI * 1e3), [self.e], D)
        self.assertGreater(unresolved.max_secular_ratio, 0.1)

    def test_raman_paths_at_one_photon_frequency(self):
        """ Two Raman paths emitting at one photon frequency share a Lindblad operator although their couplings have
            different bare rates (+/- the clock splitting): laser 1 drives g0 -> e -> g1 and laser 2, 2 x splitting below
            it, drives g1 -> e -> g0. In the interaction frame every element is static, so that operator is the group's
            scattering matrix at all times. """
        omega_b = self.omega1 - 2. * (self.E[1] - self.E[0])  # about 11.6 GHz below g1 -> e
        H = Hamiltonian(self.basis, [self.coupling_operator(0, self.Omega1, self.omega1),
                                     self.coupling_operator(1, self.Omega2, omega_b)], self.frame)
        effective_model = AdiabaticEliminator(H, [self.e], self.dissipator(self.frame))
        raman = [(matrix, nu) for matrix, nu in effective_model.scattering_matrices_by_frequency
                 if abs(matrix[0, 1]) > 0. and abs(matrix[1, 0]) > 0.]
        self.assertEqual(len(raman), 1)
        matrix, nu = raman[0]
        operator = next(L for L in effective_model.effective_dissipator.lindblad_operators
                        if np.allclose(L.get_matrix(0.), matrix, rtol=1e-12, atol=0.))
        for t in (0., 1.3e-11, 2.7e-7):  # rates are known to frequency_resolution, a phase error of up to resolution * t
            atol = (1e-9 + 2. * effective_model.frequency_resolution * t) * np.abs(matrix).max()
            np.testing.assert_allclose(operator.get_matrix(t), matrix, rtol=0., atol=atol)

    def test_interface(self):
        """ The full model is kept and results are read-only. Kept states are accepted as reduced-basis states, full-basis states
            or indices, e.g. for the differential light shift of the clock states,
            Re |Omega2|^2 / (4 (Delta + delta + i Gamma/2)) - Re |Omega1|^2 / (4 (Delta + i Gamma/2)). """
        H, D = self.hamiltonian(self.frame), self.dissipator(self.frame)
        effective_model = AdiabaticEliminator(H, [self.e], D, validity_threshold=0.05)
        self.assertIs(effective_model.full_hamiltonian, H)
        self.assertIs(effective_model.full_dissipator, D)
        # numerical frequency resolution: config.RELATIVE_FREQUENCY_RESOLUTION times the largest (optical, ~5e15 rad/s) frequency
        self.assertTrue(1. < effective_model.frequency_resolution < 1e3, effective_model.frequency_resolution)
        for name in ('effective_hamiltonian', 'effective_dissipator', 'effective_lindbladian', 'light_shifts', 'full_hamiltonian',
                     'full_dissipator', 'frequency_resolution'):
            with self.assertRaises(AttributeError):
                setattr(effective_model, name, None)
        with self.assertRaises(ValueError):
            effective_model.dropped_counter_rotating_scattering_rates[0] = 0.
        # the effective Lindbladian pairs the effective Hamiltonian and dissipator; without a dissipator, the Hamiltonian alone
        self.assertIs(effective_model.effective_lindbladian.hamiltonian, effective_model.effective_hamiltonian)
        self.assertIs(effective_model.effective_lindbladian.dissipator, effective_model.effective_dissipator)
        # light_shifts is the light-shift operator of the effective Hamiltonian, on the reduced basis
        self.assertTrue(any(operator is effective_model.light_shifts
                            for operator in effective_model.effective_hamiltonian.energy_shift_operators))
        self.assertTrue(all(any(shift.row_state is state for state in effective_model.reduced_basis.states)
                            for shift in effective_model.light_shifts.elements))
        no_dissipator = AdiabaticEliminator(H, [self.e])
        self.assertIsNone(no_dissipator.effective_dissipator)
        self.assertIsNone(no_dissipator.effective_lindbladian.dissipator)
        self.assertIs(no_dissipator.effective_lindbladian.hamiltonian, no_dissipator.effective_hamiltonian)
        dropped = no_dissipator.dropped_counter_rotating_scattering_rates
        self.assertEqual((dropped.shape, dropped.flags.writeable), ((2,), False))
        np.testing.assert_array_equal(dropped, np.zeros(2))

        # Decay rate of |e> in the dissipator: the partial rate into the basis states, sum_L |<g|L|e>|^2 (not 1 / lifetime).
        Gamma = sum(np.sum(np.abs(np.asarray(L.get_matrix(0.))[:, 2])**2) for L in D.lindblad_operators)
        shift = lambda rabi, detuning: np.real(abs(rabi)**2 / (4. * (detuning + 0.5j * Gamma)))
        expected = shift(self.Omega2, self.Delta + self.delta) - shift(self.Omega1, self.Delta)
        reduced_g0, reduced_g1 = effective_model.reduced_basis.states
        full_g0, full_g1 = effective_model.kept_states
        self.assertIsNot(full_g1, reduced_g1)
        for g1, g0 in ((reduced_g1, reduced_g0), (full_g1, full_g0), (1, 0), (full_g1, 0)):
            self.assertAlmostEqual(effective_model.differential_light_shift_between_states(g1, g0) / expected, 1., places=9)
        self.assertEqual(effective_model.differential_light_shift_between_states(full_g0, full_g1),
                         -effective_model.differential_light_shift_between_states(full_g1, full_g0))
        self.assertEqual(effective_model.light_shift_of_state(0), light_shift_vector(effective_model)[0])
        for method in ('light_shift_of_state', 'scattering_rate_of_state', 'rayleigh_scattering_rate_of_state', 'raman_scattering_rate_of_state'):
            self.assertEqual(getattr(effective_model, method)(full_g1), getattr(effective_model, method)(reduced_g1))
        self.assertEqual(effective_model.elastic_dephasing_rate_between_states(full_g0, full_g1),
                         effective_model.elastic_dephasing_rate_between_states(0, 1))
        with self.assertRaisesRegex(IonSimError, 'is eliminated'):
            effective_model.light_shift_of_state(effective_model.eliminated_states[0])
        with self.assertRaisesRegex(IonSimError, 'out of range'):
            effective_model.light_shift_of_state(2)

    def test_invalid_inputs(self):
        """ Inputs of the wrong type, and dissipator elements on eliminated states other than decay into lower-lying kept
            states (which the method does not describe), raise. """
        H, D = self.hamiltonian(self.frame), self.dissipator(self.frame)
        with self.assertRaisesRegex(IonSimError, 'lindbladian.dissipator'):
            AdiabaticEliminator(H, [self.e], Lindbladian(H, D))
        with self.assertRaisesRegex(IonSimError, 'full_dissipator must be a Dissipator, got list'):
            AdiabaticEliminator(H, [self.e], D.lindblad_operators)
        with self.assertRaisesRegex(IonSimError, 'full_hamiltonian must be a Hamiltonian'):
            AdiabaticEliminator(D, [self.e])
        sparse_H = Hamiltonian(self.basis, H.operators, self.frame, sparse=True)  # the dissipator is dense
        with self.assertRaisesRegex(IonSimError, 'same setting for sparse'):
            AdiabaticEliminator(sparse_H, [self.e], D)
        dephasing = Dissipator(self.basis, [EnergyShiftOperator.from_vector(self.basis, [0., 0., np.sqrt(1e6)])], self.frame)
        with self.assertRaisesRegex(NotImplementedError, 'Dephasing of the eliminated state'):
            AdiabaticEliminator(H, [self.e], dephasing)
        # |e><g1| out of an eliminated g1 into the kept, higher-lying e: an excitation, not an emission
        excitation = np.zeros((3, 3), dtype=complex); excitation[2, 1] = np.sqrt(1e6)
        upward = Dissipator(self.basis, [CouplingOperator.from_matrix(self.basis, excitation, 0.)], self.frame)
        with self.assertRaisesRegex(NotImplementedError, 'not an emission'):
            AdiabaticEliminator(H, [self.g1], upward)


class TestFullVersusEffective(unittest.TestCase):
    """ Neutral 171Yb, 556 nm Raman transition between the 1S0 nuclear-spin states through 3P1, detuned by 1 GHz from
        F' = 3/2. The 3P1 lifetime is artifically shortened 1000x (Gamma = 2 pi x 182 MHz) so that scattering is significant within
        the simulated time and the complex denominators (Gamma/Delta ~ 0.2) are tested.

        The frame rotates the 3P1 states at the laser frequency. Both beams have one frequency and the 1S0 states are
        degenerate, so the full Lindbladian is time-independent there and its evolution is the exact exp(L t) (an ODE
        solution has to follow the GHz excited-state coherences, ~30 s). The effective model is evolved with
        Lindbladian.evolve_supervector. """

    def test_master_equation_dynamics(self):
        base = AtomicStructure.from_species(species='171Yb', term_symbols=['S0', 'P1'])
        # Speed up lifetime for the test demonstration
        levels = [dataclasses.replace(l, lifetime=l.lifetime / 1000.) if l.term_symbol == 'P1' else l for l in base.energy_levels]
        atom = dataclasses.replace(base, energy_levels=levels)
        ground = [l for l in atom.energy_levels if l.term_symbol == 'S0']
        excited = [l for l in atom.energy_levels if l.term_symbol == 'P1']
        basis = StandardBasis([atom])
        F32 = next(l for l in excited if l.name == 'P1,3/2,3/2')
        frequency = F32.energy - ground[0].energy + TPI * 1e9
        frame = [-state.energy if state.components[0] in ground else -(ground[0].energy + frequency) for state in basis.states]
        power = 0.1e-3
        waist = 20.0e-6
        sigma = Laser.gaussian_from_frequency(frequency, power, waist, Z, CircularPolarization('+'), 0.)
        pi = Laser.gaussian_from_frequency(frequency, power, waist, X, LinearPolarization(0., ref_axis=Z), 0.3)
        operators = []
        for laser in (sigma, pi):
            operators += laser.build_carrier_coupling_operators(basis, [atom], ground, excited, 1, quantization_axis = Z)
        H = Hamiltonian(basis, operators, frame)
        D = DissipatorSpontaneousEmission.from_atomic_structure_data(basis, ground, excited, frame, coherent_channels=True)
        effective_model = AdiabaticEliminator(H, excited, D)
        self.assertLess(effective_model.max_perturbation_ratio, 0.05)
        self.assertGreater(effective_model.scattering_rate_of_state(0) * 0.5e-6, 0.1)  # > 0.1 scattering events in the simulated time

        times = np.linspace(0., 0.5e-6, 6)
        rho0 = np.zeros((len(basis.states),) * 2, dtype=complex); rho0[0, 0] = 1.
        full_lindbladian = Lindbladian(H, D)
        L = np.asarray(full_lindbladian.get_matrix(0.))
        np.testing.assert_allclose(np.asarray(full_lindbladian.get_matrix(times[-1])), L, rtol=0., atol=1e-12 * np.abs(L).max())

        rho0_vector = basis.compute_supervector_from_density_matrix(rho0)
        full_dynamics = [basis.compute_density_matrix_from_supervector(expm(L * t) @ rho0_vector) for t in times]
        effective_dynamics = evolve(effective_model.effective_lindbladian, rho0[:2, :2], times)
        kept = [basis.states.index(state) for state in effective_model.kept_states]
        self.assertEqual(kept, [0, 1])
        # the dynamics are nontrivial: population transfer and decoherence
        self.assertGreater(effective_dynamics[-1][1, 1].real, 0.1)
        for rho_full, rho_eff in zip(full_dynamics, effective_dynamics):
            np.testing.assert_allclose(rho_full[np.ix_(kept, kept)], rho_eff, atol=2e-3)  # excited population ~5e-4
            self.assertAlmostEqual(np.trace(rho_eff).real, 1., places=7)


class TestYb355(unittest.TestCase):
    """ 171Yb+ at 355 nm (33 THz above P1/2, 67 THz below P3/2), pi-polarized beam, all S1/2, P1/2 and P3/2 sublevels.
        Detuned far beyond the hyperfine structure, the sublevel-averaged results follow from the reduced elements alone. """

    @classmethod
    def setUpClass(cls):
        cls.atom = AtomicStructure.from_species(species='171Yb+', term_symbols=['S1/2', 'P1/2', 'P3/2'])
        cls.ground = [l for l in cls.atom.energy_levels if l.term_symbol == 'S1/2']
        cls.excited = [l for l in cls.atom.energy_levels if l.term_symbol != 'S1/2']
        cls.basis = StandardBasis([cls.atom])
        cls.frame = [-state.energy for state in cls.basis.states]
        cls.frequency = TPI * const.c / 355e-9
        cls.laser = Laser.gaussian_from_frequency(cls.frequency, 1., 20e-6, X, LinearPolarization(0., ref_axis=Z), 0.)
        cls.H = Hamiltonian(cls.basis, cls.laser.build_carrier_coupling_operators(cls.basis, [cls.atom], cls.ground, cls.excited, 1, quantization_axis = Z), cls.frame)
        cls.results = {}
        for coherent in (True, False):
            D = DissipatorSpontaneousEmission.from_atomic_structure_data(cls.basis, cls.ground, cls.excited, cls.frame,
                                                                         coherent_channels=coherent)
            cls.results[coherent] = cls.H.adiabatically_eliminate(cls.excited, D)

    def closed_forms(self):
        """ Scalar light shift sum_J Omega_J^2 / (12 Delta_J), its counter-rotating part -sum_J Omega_J^2 / (12 (omega + omega_J)),
            and the scattering rate sum_J Gamma_J Omega_J^2 / (12 Delta_J^2), with Omega_J = E0 <S||er||P_J> / hbar (1/3 of
            the line strength for pi light out of J = 1/2). """
        E0 = self.laser.peak_electric_field_magnitude_V_per_m
        s = self.ground[0]
        shift = counter_rotating_shift = scatter = 0.
        for J in ('P1/2', 'P3/2'):
            e = next(l for l in self.excited if l.term_symbol == J)
            rabi = E0 * const.e * const.value('Bohr radius') * reduced_dipole_matrix_element(s, e) / const.hbar
            omega_J = e.fine_energy - s.fine_energy
            detuning = self.frequency - omega_J
            shift += rabi**2 / 12. / detuning
            counter_rotating_shift -= rabi**2 / 12. / (self.frequency + omega_J)
            scatter += e.branching_ratios['S1/2'] / e.lifetime * rabi**2 / 12. / detuning**2
        return shift, counter_rotating_shift, scatter

    def test_light_shift_and_scattering(self):
        """ Sublevel-averaged light shift and scattering rate. The total scattering rate does not depend on the
            decay-channel representation, but the Rayleigh/Raman split does: with coherent channels the elastic amplitudes
            of the clock states are nearly equal and the elastic dephasing nearly vanishes; per-path (secular) operators
            give which-path information and spurious dephasing. """
        shift, _, scatter = self.closed_forms()
        for effective_model in self.results.values():
            self.assertLess(effective_model.max_perturbation_ratio, 1e-3)
            # the hyperfine corrections average out over the S1/2 sublevels at first order in omega_HF / Delta
            self.assertAlmostEqual(np.mean(light_shift_vector(effective_model)) / shift, 1., delta=1e-4)
            self.assertAlmostEqual(np.mean([effective_model.scattering_rate_of_state(i) for i in range(4)]) / scatter, 1., delta=1e-4)
        coherent, secular = self.results[True], self.results[False]
        names = [s.name for s in coherent.reduced_basis.states]
        a, b = names.index('S1/2,0,0'), names.index('S1/2,1,0')
        self.assertAlmostEqual(coherent.scattering_rate_of_state(a) / secular.scattering_rate_of_state(a), 1., places=10)
        self.assertLess(coherent.elastic_dephasing_rate_between_states(a, b), 1e-5 * coherent.scattering_rate_of_state(a))
        self.assertGreater(secular.elastic_dephasing_rate_between_states(a, b), 0.1 * secular.scattering_rate_of_state(a))
        np.testing.assert_allclose(light_shift_vector(coherent), light_shift_vector(secular), rtol=1e-12)

    def test_counter_rotating_light_shift(self):
        """ With counter-rotating terms the scalar shift is sum_J Omega_J^2 / 12 [1/Delta_J - 1/(omega + omega_J)]. At 355 nm
            the P1/2 and P3/2 rotating-wave terms nearly cancel, so the counter-rotating terms change the shift by a large
            factor. Scattering stays at the rotating-wave level: counter-rotating paths are dropped and reported. """
        operators = self.laser.build_carrier_coupling_operators(self.basis, [self.atom], self.ground, self.excited, 1,
                                                                quantization_axis=Z, include_counter_rotating=True)
        H = Hamiltonian(self.basis, operators, self.frame)
        D = DissipatorSpontaneousEmission.from_atomic_structure_data(self.basis, self.ground, self.excited, self.frame, coherent_channels=True)
        effective_model = AdiabaticEliminator(H, self.excited, D, rwa_rate_cutoff=TPI * 1e13)
        # co x counter-rotating cross terms near 2 omega are diagonal: time-averaged, one per ground state, not dropped
        self.assertEqual(effective_model.dropped_fast_couplings, [])
        self.assertEqual(len(effective_model.averaged_out_shifts), 4)
        self.assertTrue(all(term['rate'] > TPI * 1e13 for term in effective_model.averaged_out_shifts))
        rotating_wave, counter, _ = self.closed_forms()
        rwa = self.results[True]
        self.assertAlmostEqual(np.mean(light_shift_vector(effective_model)) / (rotating_wave + counter), 1., delta=1e-4)
        self.assertAlmostEqual(np.mean(light_shift_vector(rwa)) / rotating_wave, 1., delta=1e-4)
        self.assertGreater(rotating_wave / (rotating_wave + counter), 2.)  # the rotating-wave shift is >2x too large here
        # scattering is unchanged (rotating-wave level); the dropped counter-rotating paths are a small incoherent rate
        for i in range(4):
            self.assertAlmostEqual(effective_model.scattering_rate_of_state(i) / rwa.scattering_rate_of_state(i), 1., places=10)
        dropped = effective_model.dropped_counter_rotating_scattering_rates
        np.testing.assert_array_equal(rwa.dropped_counter_rotating_scattering_rates, np.zeros(4))
        for i in range(4):
            self.assertGreater(dropped[i], 0.)
            self.assertLess(dropped[i], 1e-2 * rwa.scattering_rate_of_state(i))


if __name__ == '__main__':
    unittest.main()
