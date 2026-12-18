#***************************************************************************************************
# Copyright 2026 National Technology & Engineering Solutions of Sandia, LLC (NTESS).
# Under the terms of Contract DE-NA0003525 with NTESS, the U.S. Government retains certain rights
# in this software.
# Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except
# in compliance with the License. You may obtain a copy of the License at
# http://www.apache.org/licenses/LICENSE-2.0 or in the LICENSE.md file in the root IonSim directory.
#***************************************************************************************************

import unittest
import numpy as np
from ionsim.basis import StandardBasis
from ionsim.operators import CouplingOperator, EnergyShiftOperator
from ionsim.named_operators import Pauli
from ionsim.degree_of_freedom import AtomicStructure
from ionsim.hamiltonian import Hamiltonian
from ionsim.testing import assert_array_close

class TestHamiltonian(unittest.TestCase):

    def setUp(self):
        # Set up the basis and coupling operators for the tests
        spin_a = AtomicStructure.from_species(species='171Yb+', term_symbols=['S1/2'], level_names=['S1/2,0,0', 'S1/2,1,0'])
        spin_b = AtomicStructure.from_species(species='171Yb+', term_symbols=['S1/2'], level_names=['S1/2,0,0', 'S1/2,1,0'])
        self.basis = StandardBasis([spin_a, spin_b])  # 00, 01, 10, 11 

        rabi_rate = 100e3 * 2 * np.pi  # rad./s
        omega = spin_a.energy_levels[1].energy - spin_a.energy_levels[0].energy
        static_operator = rabi_rate / 2 * Pauli.plus

        operator_a = CouplingOperator.from_matrix(self.basis, static_operator, omega, [spin_a])
        operator_b = CouplingOperator.from_matrix(self.basis, static_operator, omega, [spin_b])
        
        interaction_frame_energies = [-1 * state.energy for state in self.basis.states]
        self.hamiltonian = Hamiltonian(self.basis, [operator_a, operator_b], interaction_frame_energies, sparse=False)

    def test_hamiltonian_matrix_function(self):
        """Test the Hamiltonian function at time t=0."""
        H0 = self.hamiltonian.get_matrix(0)
        expected_shape = (self.hamiltonian.size, self.hamiltonian.size)
        self.assertEqual(H0.shape, expected_shape)
        self.assertTrue(np.all(np.isfinite(H0)))

    def test_action_matches_matrix(self):
        """Test that applying the Hamiltonian to a wavefunction, or to the columns of a matrix, equals multiplying by its matrix.
        Incorporates Hermitian, sparse or dense, zero and nonzero oscillation rates, overlapping couplings, real and complex coupling
        modulation, a modulated energy shift and a prefactor, unmodulated couplings beside a modulated energy shift, and a
        Hamiltonian with no couplings."""
        spin_a, spin_b = self.basis.degrees_of_freedom
        omega = spin_a.energy_levels[1].energy - spin_a.energy_levels[0].energy
        frame_energies = [-1 * state.energy + 2*np.pi*5e4 * i for i, state in enumerate(self.basis.states)]  # offsets make H0 nonzero
        mod, other_mod = lambda t: np.cos(2*np.pi*1e5 * t), lambda t: np.exp(1j * 2*np.pi*2e5 * t)
        coupling = lambda strength, detuning, dof, mod=None: CouplingOperator.from_matrix(self.basis, strength * Pauli.plus, omega + detuning, [dof], mod)
        shift = EnergyShiftOperator.from_matrix(self.basis, 2*np.pi*3e4 * Pauli.Z, [spin_b], mod)
        operator_lists = [
            [shift],
            [coupling(1e5, 1e6, spin_a, mod), coupling(2e5, 0., spin_b, other_mod), coupling(3e5, -1e6, spin_a), shift],
            [coupling(1e5, 1e6, spin_a), coupling(3e5, -1e6, spin_b), shift],  # unmodulated couplings beside a modulated energy shift
        ]
        rng = np.random.default_rng(0)
        wavefunction, matrix = rng.normal(size=4) + 1j * rng.normal(size=4), rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
        for i, operators in enumerate(operator_lists):
            for sparse in [False, True]:
                hamiltonian = Hamiltonian(self.basis, operators, frame_energies, sparse=sparse, prefactor=0.7)
                for t in [0., 1.3e-6]:
                    with self.subTest(operators=i, sparse=sparse, t=t):
                        H = hamiltonian.get_matrix(t).toarray() if sparse else hamiltonian.get_matrix(t)
                        assert_array_close(H, H.conj().T, rtol=0, atol=1e-8)
                        if i == 0:  # no couplings: H(t) = prefactor (diag(E_s + frame energy_s) + f(t) S), from the definition
                            H0 = np.diag([state.energy + frame for state, frame in zip(self.basis.states, frame_energies)])
                            assert_array_close(H, 0.7 * (H0 + mod(t) * shift.static_matrix), rtol=1e-12, atol=1e-8)
                        assert_array_close(hamiltonian.right_multiply_by(wavefunction, t), H @ wavefunction, rtol=1e-12, atol=1e-8)
                        assert_array_close(hamiltonian.right_multiply_by(matrix, t), H @ matrix, rtol=1e-12, atol=1e-8)
                        # the stored entries (with H0, the conjugate couplings and the prefactor) sum to H(t)
                        H_from_entries = np.zeros((4, 4), dtype=complex)
                        for row, column, strength, rate, f in hamiltonian.stored_entries():
                            H_from_entries[row, column] += strength * (1. if f is None else f(t)) * np.exp(-1j * rate * t)
                        assert_array_close(H_from_entries, H, rtol=1e-12, atol=1e-8)

    def test_evolve_wavefunction(self):
        """Test the evolution of a wavefunction."""
        duration = np.pi / (100e3 * 2 * np.pi)  # duration based on rabi_rate
        wavefunction = np.array([1, 0, 0, 0])
        times = np.linspace(0, duration, 21)

        ts, ys = self.hamiltonian.evolve_wavefunction(wavefunction, duration, times, ode_solver='odeintz')
        
        self.assertEqual(len(ts), len(ys))
        self.assertEqual(len(ys[0]), len(wavefunction))  # Check that the output wavefunction has the correct size

        # Check that the final state is close to expected values (generated from a version of the code believed to be correct)
        expected_final_states = [
            np.array([1.+0.j, 0.+0.j, 0.+0.j, 0.+0.j]),
            np.array([0.993844170389312+0.j, 0.-0.07821724320603j, 0.-0.07821724320603j, -0.006155829610687+0.j]),
            np.array([0.975528252087859+0.j, 0.-0.154508522267863j,0.-0.154508522267863j,-0.024471747912141+0.j]),
            np.array([0.945503251341548+0.j, 0.-0.226995257659482j, 0.-0.226995257659482j, -0.054496748658451+0.j]),
            np.array([ 0.904508480846667+0.j, 0.-0.293892629188798j, 0.-0.293892629188798j, -0.095491519153333+0.j]),
            np.array([ 0.853553366733968+0.j, 0.-0.353553385120494j, 0.-0.353553385120494j, -0.146446633266032+0.j]),
            np.array([ 0.79389260933487 +0.j, 0.-0.404508487237185j, 0.-0.404508487237185j, -0.206107390665129+0.j]),
            np.array([ 0.726995240291916+0.j, 0.-0.445503250981497j, 0.-0.445503250981497j, -0.273004759708083+0.j]),
            np.array([ 0.654508492796428+0.j, 0.-0.475528244447519j, 0.-0.475528244447519j, -0.345491507203571+0.j]),
            np.array([ 0.578217232903036+0.j, 0.-0.493844155114556j, 0.-0.493844155114556j, -0.421782767096963+0.j]),
            np.array([ 0.500000006148127+0.j, 0.-0.499999984321081j, 0.-0.499999984321081j, -0.499999993851873+0.j]),
            np.array([ 0.421782784106066+0.j, 0.-0.493844155013673j, 0.-0.493844155013673j, -0.578217215893933+0.j]),
            np.array([ 0.345491529936832+0.j, 0.-0.475528246108701j, 0.-0.475528246108701j, -0.654508470063168+0.j]),
            np.array([ 0.273004786746149+0.j, 0.-0.445503256202241j, 0.-0.445503256202241j, -0.72699521325385 +0.j]),
            np.array([ 0.206107417808794+0.j, 0.-0.404508499654357j, 0.-0.404508499654357j, -0.793892582191205+0.j]),
            np.array([ 0.146446658536204+0.j, 0.-0.353553403519748j, 0.-0.353553403519748j, -0.853553341463795+0.j]),
            np.array([ 0.095491554957102+0.j, 0.-0.293892651275968j, 0.-0.293892651275968j, -0.904508445042897+0.j]),
            np.array([ 0.054496787855274+0.j, 0.-0.226995286734186j, 0.-0.226995286734186j, -0.945503212144725+0.j]),
            np.array([ 0.024471780303071+0.j, 0.-0.154508539917327j, 0.-0.154508539917327j, -0.975528219696929+0.j]),
np.array([ 0.006155855921655+0.j, 0.-0.078217279132654j, 0.-0.078217279132654j, -0.993844144078344+0.j]),

np.array([ 0.000000015710129+0.j, 0.-0.000000050022058j, 0.-0.000000050022058j, -0.999999984289871+0.j]),
        ]

        for i, (expected, actual) in enumerate(zip(expected_final_states, ys)):
            with self.subTest(i=i, expected=expected, actual=actual):
                assert_array_close(actual, expected)

    def test_time_steps(self):
        """Test the time steps generated during wavefunction evolution."""
        duration = np.pi / (100e3 * 2 * np.pi)  # duration based on rabi_rate
        wavefunction = np.array([1, 0, 0, 0])
        times = np.linspace(0, duration, 21)

        ts, ys = self.hamiltonian.evolve_wavefunction(wavefunction, duration, times, ode_solver='odeintz')

        # Check that the time steps are correct
        expected_time_steps = np.linspace(0, duration, 21)
        assert_array_close(ts, expected_time_steps)

if __name__ == '__main__':
    unittest.main()
