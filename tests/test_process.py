#***************************************************************************************************
# Copyright 2026 National Technology & Engineering Solutions of Sandia, LLC (NTESS).
# Under the terms of Contract DE-NA0003525 with NTESS, the U.S. Government retains certain rights
# in this software.
# Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except
# in compliance with the License. You may obtain a copy of the License at
# http://www.apache.org/licenses/LICENSE-2.0 or in the LICENSE.md file in the root IonSim directory.
#***************************************************************************************************

import unittest
from unittest import mock
from dataclasses import replace

import numpy as np
from scipy.linalg import expm

from ionsim.process import Gate, Circuit
from ionsim.degree_of_freedom import AtomicStructure, MotionalMode
from ionsim.basis import StandardBasis, PauliProductBasis
from ionsim.named_operators import Unitary, Pauli, Fock
from ionsim.noise import Noise
from ionsim.operators import EnergyShiftOperator, CouplingOperator, GeneralOperator
from ionsim.hamiltonian import Hamiltonian
from ionsim.lindbladian import Dissipator, Lindbladian
from ionsim.ionsim_error import IonSimError
from ionsim.config import MAX_STATES_FOR_DEFAULT_LINDBLADIAN_EXPONENTIAL, MAX_STATES_FOR_DEFAULT_HAMILTONIAN_EXPONENTIAL
from ionsim.state import State 
from ionsim.testing import assert_array_close

class TestProcess(unittest.TestCase):

    def setUp(self):
        """Set up the necessary objects for testing."""
        self.spin_a = AtomicStructure.from_species(species='171Yb+', term_symbols=['S1/2'], level_names=['S1/2,0,0', 'S1/2,1,0'])
        self.spin_b = AtomicStructure.from_species(species='171Yb+', term_symbols=['S1/2'], level_names=['S1/2,0,0', 'S1/2,1,0'])
        self.spin_c = AtomicStructure.from_species(species='171Yb+', term_symbols=['S1/2','P1/2'], level_names=['S1/2,0,0', 'S1/2,1,0','P1/2,1,-1'])
        self.basis = StandardBasis([self.spin_a, self.spin_b])

        self.Sx = Gate.from_unitary(self.basis, Unitary.sqrtX, [self.spin_a])

        xs = np.linspace(-np.pi, np.pi, 21)
        self.phi_noise = Noise.from_named_pdf('phi', 'gaussian', {'standard_deviation': np.pi/10}, xs)
        self.noisy_phi_gate = Gate.from_unitary_function(
            self.basis, Unitary.R, {'phi': 0, 'theta': np.pi/2}, [self.spin_a], self.phi_noise,
        )

        self.theta_noise = Noise.from_named_pdf('theta', 'gaussian', {'standard_deviation': np.pi/10}, xs)
        self.noisy_theta_gate = Gate.from_unitary_function(
            self.basis, Unitary.R, {'phi': 0, 'theta': np.pi/2}, [self.spin_a], self.theta_noise,
        )

    def test_R_hamiltonian_matches_unitary(self):
        """ Test that R hamiltonian produces a unitary evolution operator that matches expected value """ 
        basis = StandardBasis([self.spin_a])  # 00, 01, 10, 11 

        rabi_rate = 100e3 * 2 * np.pi  # rad./s
        omega = self.spin_a.energy_levels[1].energy - self.spin_a.energy_levels[0].energy
        static_operator = (rabi_rate / 2) * Pauli.plus
        theta = np.pi/16.
        duration = theta/rabi_rate

        operator_a = CouplingOperator.from_matrix(basis, static_operator, omega) 
        
        interaction_frame_energies = [-1 * state.energy for state in basis.states]
        hamiltonian = Hamiltonian(basis, [operator_a], interaction_frame_energies, sparse=False)
        X_pi16_gate = Gate.from_hamiltonian(basis, hamiltonian, duration)
        
        # Check R gate unitary matrix form  
        X_pi16_ref = Unitary.R(0., theta) 
        assert_array_close(X_pi16_ref, X_pi16_gate.unitary, rtol=1e-6, atol=1e-6) # we expect agreement up to numerical timestep error and precision  

        # A drive phase of pi/2 gives a rotation about Y, whose matrix is not symmetric, so the process matrix also checks the ordering of U.
        operator_y = CouplingOperator.from_matrix(basis, static_operator * np.exp(1j*np.pi/2), omega)
        Y_pi16_gate = Gate.from_hamiltonian(basis, Hamiltonian(basis, [operator_y], interaction_frame_energies, sparse=False), duration)
        assert_array_close(Gate.from_unitary(basis, Unitary.R(np.pi/2, theta), [self.spin_a]).process_matrix, Y_pi16_gate.process_matrix, rtol=1e-6, atol=1e-6)


    def test_noisy_phi_gate_process_fidelity(self):
        """Test the process fidelity of the noisy phi gate."""
        fidelity = self.noisy_phi_gate.compute_process_fidelity(self.Sx.process_matrix)
        self.assertAlmostEqual(fidelity, 0.9535335189419549, places=14)

    def test_noisy_theta_gate_process_fidelity(self):
        """Test the process fidelity of the noisy theta gate."""
        fidelity = self.noisy_theta_gate.compute_process_fidelity(self.Sx.process_matrix)
        self.assertAlmostEqual(fidelity, 0.9759249157026244, places=14)

    def test_extra_noisy_gate_process_fidelity(self):
        """Test the process fidelity of the extra noisy gate."""
        extra_noisy_gate = Gate.from_process_matrix_function(
            self.basis, self.noisy_phi_gate.process_matrix_function, {'phi': 0, 'theta': np.pi/2}, self.theta_noise,
        )
        fidelity = extra_noisy_gate.compute_process_fidelity(self.Sx.process_matrix)
        self.assertAlmostEqual(fidelity, 0.9306176541502549, places=14)

    def test_gate_parameter_ordering(self):
        """Test removal of a bug where Gate creation depended on parameter ordering."""
        g0 = Gate.from_unitary_function(self.basis, Unitary.R, {'phi': 0, 'theta': np.pi/2}, [self.spin_a], self.phi_noise)
        g1 = Gate.from_unitary_function(self.basis, Unitary.R, {'theta': np.pi/2, 'phi': 0}, [self.spin_a], self.phi_noise)
        np.testing.assert_array_equal(g0.process_matrix, g1.process_matrix)

    def test_ramsey_circuit_process_fidelity(self):
        """Test the process fidelity of the Ramsey circuit."""
        ramsey = Circuit.from_gates(
            [
                Gate.from_unitary(self.basis, Unitary.sqrtX, [self.spin_a]),
                Gate.from_unitary_function(self.basis, Unitary.R, {'phi': 0, 'theta': np.pi/2}, [self.spin_a], self.phi_noise),
            ],
            self.theta_noise,
        )
        fidelity = ramsey.compute_process_fidelity(Gate.from_unitary(self.basis, Unitary.X, [self.spin_a]).process_matrix)
        self.assertAlmostEqual(fidelity, 0.9306176541502548, places=14)

        # Test computing outcome probabilities 
        outcome_operator = EnergyShiftOperator.from_matrix(self.basis, np.kron(Pauli.projector_1, Pauli.projector_0)) 
        initial_state = State.from_coefficients(self.basis, [1., 0., 0., 0.]) 

        outcome_probability = ramsey.predict_outcome_probabilities(initial_state, [outcome_operator]) 
        self.assertAlmostEqual(outcome_probability[0], 0.9530090510307307, places = 10)

    def test_pauli_transfer_matrix_computations(self):
        noisy_gate = self.noisy_phi_gate
        noisy_gate_pauli = noisy_gate.convert_to_pauli_basis()
        Sx_pauli = self.Sx.convert_to_pauli_basis()

        fidelity = noisy_gate_pauli.compute_process_fidelity(Sx_pauli.process_matrix)
        self.assertAlmostEqual(fidelity, 0.9535335189419549, places=14)

    def test_Raman_gate(self):
        full_basis = StandardBasis([self.spin_c])
        target_rabi_rate = 10 * 2 * np.pi * 1E3 # rad/s 
        detuning = -2. * 2. * np.pi * 1E9
        rabi_rate = np.sqrt(np.abs(detuning) * 2. * target_rabi_rate) 

        omega1 = self.spin_c.energy_levels[2].energy - self.spin_c.energy_levels[0].energy + detuning
        omega2 = self.spin_c.energy_levels[2].energy - self.spin_c.energy_levels[1].energy + detuning
        omega_qubit = self.spin_c.energy_levels[1].energy - self.spin_c.energy_levels[0].energy
        assert (np.abs(omega1 - omega2) - omega_qubit)/(2*np.pi)/1E3 < 1.E-2, 'Raman resonance condition is violated.'

        size = len(full_basis.states)
        static_operator1 = np.zeros((size, size))
        static_operator1[2, 0] = rabi_rate/2. 
        static_operator2 = np.zeros((size, size))
        static_operator2[2, 1] = -rabi_rate/2.  # phase of pi

        raising_op1 = CouplingOperator.from_matrix(full_basis, static_operator1, omega1, [self.spin_c])
        raising_op2 = CouplingOperator.from_matrix(full_basis, static_operator2, omega2, [self.spin_c])
        
        interaction_frame_energies = [-1 * state.energy for state in full_basis.states]
        hamiltonian = Hamiltonian(full_basis, [raising_op1, raising_op2], interaction_frame_energies, sparse=False)

        theta = np.pi/16.
        duration = (np.pi/16.)/target_rabi_rate
        undesired_levels = [self.spin_c.energy_levels[2]] # P1/2 level to project out        
        #projection_input = {'levels' : undesired_levels}
        dt = 0.002 * 1E-6 
        times = np.arange(0, duration + dt, dt)
        X_pi16_Raman_gate = Gate.from_hamiltonian(full_basis, hamiltonian, duration, levels_to_project = undesired_levels, ode_solver = 'odeintz', time_evals = times) 
        reduced_basis = X_pi16_Raman_gate.basis

        # Process fidelity 
        X_pi16_ref = Unitary.R(0., theta) 

        X_pi16_ref = Gate.from_unitary(reduced_basis, X_pi16_ref, reduced_basis.degrees_of_freedom)

        process_fidelity = X_pi16_Raman_gate.compute_process_fidelity(X_pi16_ref.process_matrix)
        self.assertAlmostEqual(process_fidelity, 0.999998720951, places=8)

        # Test pauli transfer matrix and pauli error rate calculations 
        import scipy
        error_channel_as_gate = Gate(reduced_basis, X_pi16_Raman_gate.process_matrix @ scipy.linalg.inv(X_pi16_ref.process_matrix))   
        error_rates = error_channel_as_gate.compute_pauli_error_rates()        
        # I <==> gate occurs as intended (no error); should be equal to process fidelity 
        self.assertAlmostEqual(0.9999987209516402, error_rates["I"].real, places=10)
        self.assertAlmostEqual(process_fidelity, error_rates["I"].real, places=10)

    def test_pauli_transfer_matrix(self):
        standard_2Q_basis = StandardBasis([self.spin_a, self.spin_b])
        Pauli_2Q_basis = PauliProductBasis([self.spin_a, self.spin_b]) 
        CZ_unitary = np.diag([1., 1., 1., -1.])

        CZ_gate_standard = Gate.from_unitary(standard_2Q_basis, CZ_unitary, [self.spin_a, self.spin_b])

        CZ_pauli_basis_gate = CZ_gate_standard.convert_to_pauli_basis()
        CZ_ptm = CZ_pauli_basis_gate.process_matrix

        test_diag_elements = ["II", "IZ", "ZI", "ZZ"] 
        expected_diag_values = [1., 1., 1., 1.]

        for i, diag_element in enumerate(test_diag_elements):
            indx = Pauli_2Q_basis.index_of_label(diag_element)
            self.assertEqual(CZ_ptm[indx, indx], expected_diag_values[i]) 

        test_offdiag_elements = [("IX", "II"), ("ZX", "IX"), ("IX", "ZX"), ("YX", "XY"), ("XZ", "XI"), ("YY", "XX"), ("YI", "XZ")]
        expected_offdiag_values = [0., 1., 1., -1., 1., 1., 0.]
        for k, offdiag_element in enumerate(test_offdiag_elements):
            i, j = Pauli_2Q_basis.indices_of_pauli_transfer_matrix_from_labels(*offdiag_element)
            self.assertEqual(CZ_ptm[i, j], expected_offdiag_values[k]) 


def _red_sideband_lindbladian(basis, coupled_spin, dephased_spin, mode, coupling_rate, decay_rate):
    """Resonant red sideband g (e^{i phi} sigma_+ a + h.c.) on coupled_spin, dephasing sqrt(gamma) Z on dephased_spin, and motional
        damping sqrt(gamma) a."""
    qubit_frequency = coupled_spin.energy_levels[1].energy - coupled_spin.energy_levels[0].energy
    mode_frequency = mode.energy_levels[1].energy - mode.energy_levels[0].energy
    raise_spin = basis.enlarge_one_dof_matrix(Pauli.plus, coupled_spin)
    lower_motion = basis.enlarge_one_dof_matrix(Fock.lowering(len(mode.energy_levels)), mode)
    frame_energies = [-state.energy for state in basis.states]

    coupling = CouplingOperator.from_matrix(basis, coupling_rate * np.exp(0.7j) * raise_spin @ lower_motion, qubit_frequency - mode_frequency)
    hamiltonian = Hamiltonian(basis, [coupling], frame_energies, sparse=False)
    lindblad_operators = [
        GeneralOperator.from_matrix(basis, np.sqrt(decay_rate) * basis.enlarge_one_dof_matrix(Pauli.Z, dephased_spin)),
        GeneralOperator.from_matrix(basis, np.sqrt(decay_rate) * lower_motion),
    ]
    dissipator = Dissipator(basis, lindblad_operators, frame_energies)
    return hamiltonian, Lindbladian(hamiltonian=hamiltonian, dissipator=dissipator)


class TestGateFromLindbladian(unittest.TestCase):

    def setUp(self):
        self.spins = [
            AtomicStructure.from_species(species='171Yb+', term_symbols=['S1/2'], level_names=['S1/2,0,0', 'S1/2,1,0'])
            for _ in range(2)
        ]
        self.mode = MotionalMode.from_frequency(frequency=2*np.pi * 3e6, fock_dimension=4)
        self.coupling_rate, self.decay_rate, self.duration = 2*np.pi * 20e3, 5e3, 30e-6
        # Mixed motional state with complex coherences, so a transposed or conjugated insertion is detected.
        psi = np.array([1., 1j, 0., 0.])/np.sqrt(2)
        self.rho_motion = 0.5 * np.diag([0.6, 0.3, 0.1, 0.]) + 0.5 * np.outer(psi, psi.conj())

    def test_matrix_exponential_paths_match_master_equation(self):
        """Test both matrix-exponential paths agree with the master-equation path."""
        mode = MotionalMode.from_frequency(frequency=2*np.pi * 3e6, fock_dimension=2)  # small, since all 16 columns are solved
        basis = StandardBasis([self.spins[0], mode])
        _, lindbladian = _red_sideband_lindbladian(basis, self.spins[0], self.spins[0], mode, self.coupling_rate, self.decay_rate)
        rho_motion = np.array([[0.7, 0.3j], [-0.3j, 0.3]])
        for tracing_out in [{}, {'dofs_to_trace_out': [mode], 'initial_density_matrices_for_dofs_to_trace_out': [rho_motion]}]:
            gate = Gate.from_lindbladian(basis, lindbladian, self.duration, lindbladian_time_independent=False, **tracing_out)
            for option in ['lindbladian_time_independent', 'lindbladian_commutes_at_later_times']:
                with self.subTest(option=option, tracing_out=bool(tracing_out)):
                    with mock.patch.object(State, 'propagate_using_master_equation') as solve:
                        fast_gate = Gate.from_lindbladian(basis, lindbladian, self.duration, **tracing_out, **{option: True})
                    solve.assert_not_called()
                    self.assertEqual(fast_gate.process_matrix.shape, gate.process_matrix.shape)
                    assert_array_close(fast_gate.process_matrix, gate.process_matrix, rtol=0, atol=1e-6)

    def test_sparse_lindbladian(self):
        """ Test that a sparse Lindbladian gives the gate of the dense one on every evolution, the default included. """
        basis = StandardBasis([self.spins[0], self.mode])
        _, dense = _red_sideband_lindbladian(basis, self.spins[0], self.spins[0], self.mode, self.coupling_rate, self.decay_rate)
        H, D = dense.hamiltonian, dense.dissipator
        sparse = Lindbladian(hamiltonian=Hamiltonian(basis, H.operators, H.rotating_frame_energies, sparse=True),
                             dissipator=Dissipator(basis, D.operators, D.rotating_frame_energies, sparse=True))
        reference = Gate.from_lindbladian(basis, dense, self.duration, lindbladian_time_independent=False)
        for options in [{}, {'lindbladian_time_independent': True}, {'lindbladian_time_independent': False},
                        {'lindbladian_time_independent': False, 'lindbladian_commutes_at_later_times': True}]:
            with self.subTest(**options):
                gate = Gate.from_lindbladian(basis, sparse, self.duration, **options)
                assert_array_close(gate.process_matrix, reference.process_matrix, rtol=0, atol=1e-6)

    def test_default_is_matrix_exponential_for_small_time_independent_gates(self):
        """ For a time-independent Lindbladian on few states, the default gate is the matrix-exponential gate: it solves no ODE and
            matches the master equation. """
        basis = StandardBasis([self.spins[0], self.mode])
        _, lindbladian = _red_sideband_lindbladian(basis, self.spins[0], self.spins[0], self.mode, self.coupling_rate, self.decay_rate)
        self.assertTrue(lindbladian.is_time_independent)
        master = Gate.from_lindbladian(basis, lindbladian, self.duration, lindbladian_time_independent=False)
        with mock.patch.object(State, 'propagate_using_master_equation') as solve:
            default = Gate.from_lindbladian(basis, lindbladian, self.duration)
        solve.assert_not_called()
        assert_array_close(default.process_matrix, master.process_matrix, rtol=0, atol=1e-6)

    def test_default_solves_master_equation_above_the_size_cap_or_when_tracing_out(self):
        """ Above MAX_STATES_FOR_DEFAULT_LINDBLADIAN_EXPONENTIAL states, or when a DoF is traced out, a time-independent Lindbladian is solved by
            the master equation. Passing lindbladian_time_independent=True still gives the matrix exponential. """
        basis = StandardBasis([self.spins[0], self.mode])
        _, lindbladian = _red_sideband_lindbladian(basis, self.spins[0], self.spins[0], self.mode, self.coupling_rate, self.decay_rate)
        tracing_out = {'dofs_to_trace_out': [self.mode], 'initial_density_matrices_for_dofs_to_trace_out': [self.rho_motion]}
        for cap, options in [(4, {}), (MAX_STATES_FOR_DEFAULT_LINDBLADIAN_EXPONENTIAL, tracing_out)]:
            with self.subTest(cap=cap, tracing_out=bool(options)), mock.patch('ionsim.process.MAX_STATES_FOR_DEFAULT_LINDBLADIAN_EXPONENTIAL', cap):
                with mock.patch.object(State, 'propagate_using_master_equation', autospec=True, side_effect=State.propagate_using_master_equation) as solve:
                    Gate.from_lindbladian(basis, lindbladian, self.duration, **options)
                self.assertGreater(solve.call_count, 0)
                with mock.patch.object(State, 'propagate_using_master_equation') as solve_explicit:
                    Gate.from_lindbladian(basis, lindbladian, self.duration, lindbladian_time_independent=True, **options)
                solve_explicit.assert_not_called()

    def test_time_dependent_lindbladian_solves_master_equation_by_default(self):
        """ A modulated coupling makes the Lindbladian time dependent: the default solves the master equation. An explicit
            lindbladian_time_independent=True is not checked, and gives exp(L(0) t). """
        basis = StandardBasis([self.spins[0], self.mode])
        hamiltonian, lindbladian = _red_sideband_lindbladian(basis, self.spins[0], self.spins[0], self.mode, self.coupling_rate, self.decay_rate)
        modulated_operators = [replace(op, modulation_function=lambda t: 1. + 0.5 * np.cos(2 * np.pi * 1e4 * t)) for op in hamiltonian.operators]
        modulated = Lindbladian(hamiltonian=Hamiltonian(basis, modulated_operators, hamiltonian.rotating_frame_energies, sparse=False),
                                dissipator=lindbladian.dissipator)
        self.assertFalse(modulated.is_time_independent)
        with mock.patch.object(State, 'propagate_using_master_equation', autospec=True, side_effect=State.propagate_using_master_equation) as solve:
            Gate.from_lindbladian(basis, modulated, self.duration)
        self.assertGreater(solve.call_count, 0)
        gate = Gate.from_lindbladian(basis, modulated, self.duration, lindbladian_time_independent=True)
        assert_array_close(gate.process_matrix, expm(modulated.get_matrix(0) * self.duration), rtol=0, atol=1e-12)

    def test_from_hamiltonian_default_is_unitary_exponential_for_small_time_independent_hamiltonians(self):
        """ Test that for a time-independent Hamiltonian on few states, the default gate comes from the unitary exponential: it solves no
            ODE and matches the Schrodinger equation, with and without tracing out, for a dense and a sparse Hamiltonian. """
        basis = StandardBasis([self.spins[0], self.mode])
        dense, _ = _red_sideband_lindbladian(basis, self.spins[0], self.spins[0], self.mode, self.coupling_rate, self.decay_rate)
        sparse = Hamiltonian(basis, dense.operators, dense.rotating_frame_energies, sparse=True)
        self.assertTrue(dense.is_time_independent)
        tracing_out = {'dofs_to_trace_out': [self.mode], 'initial_wavefunctions_for_dofs_to_trace_out': [np.eye(4)[1]]}
        for hamiltonian in [dense, sparse]:
            for options in [{}, tracing_out]:
                with self.subTest(sparse=hamiltonian is sparse, tracing_out=bool(options)):
                    schrodinger = Gate.from_hamiltonian(basis, hamiltonian, self.duration, hamiltonian_time_independent=False, **options)
                    with mock.patch.object(State, 'propagate_using_schrodinger_equation') as solve:
                        default = Gate.from_hamiltonian(basis, hamiltonian, self.duration, **options)
                    solve.assert_not_called()
                    assert_array_close(default.process_matrix, schrodinger.process_matrix, rtol=0, atol=1e-6)

    def test_from_hamiltonian_default_solves_schrodinger_equation_otherwise(self):
        """ Test that the default solves the Schrodinger equation above MAX_STATES_FOR_DEFAULT_HAMILTONIAN_EXPONENTIAL states or for a
            time-dependent Hamiltonian, and that hamiltonian_time_independent=True gives exp(-i H(0) t), unchecked. """
        basis = StandardBasis([self.spins[0], self.mode])
        hamiltonian, _ = _red_sideband_lindbladian(basis, self.spins[0], self.spins[0], self.mode, self.coupling_rate, self.decay_rate)
        modulated = Hamiltonian(basis, [replace(op, modulation_function=lambda t: 1. + 0.5 * np.cos(2 * np.pi * 1e4 * t)) for op in hamiltonian.operators],
                                hamiltonian.rotating_frame_energies, sparse=False)
        self.assertFalse(modulated.is_time_independent)
        for label, H, cap in [('above the cap', hamiltonian, 4), ('time dependent', modulated, MAX_STATES_FOR_DEFAULT_HAMILTONIAN_EXPONENTIAL)]:
            with self.subTest(label), mock.patch('ionsim.process.MAX_STATES_FOR_DEFAULT_HAMILTONIAN_EXPONENTIAL', cap):
                with mock.patch.object(State, 'propagate_using_schrodinger_equation', autospec=True, side_effect=State.propagate_using_schrodinger_equation) as solve:
                    Gate.from_hamiltonian(basis, H, self.duration)
                self.assertGreater(solve.call_count, 0)
                with mock.patch.object(State, 'propagate_using_schrodinger_equation') as solve:
                    gate = Gate.from_hamiltonian(basis, H, self.duration, hamiltonian_time_independent=True)
                solve.assert_not_called()
                assert_array_close(gate.unitary, expm(-1j * H.get_matrix(0) * self.duration), rtol=0, atol=1e-12)

    def test_projection_by_states_of_whole_levels_matches_levels(self):
        """ States that make up whole levels project onto the same product basis as those levels, on the master equation and on both
            matrix-exponential paths. """
        basis = StandardBasis([self.spins[0], self.mode])
        _, lindbladian = _red_sideband_lindbladian(basis, self.spins[0], self.spins[0], self.mode, self.coupling_rate, self.decay_rate)
        top_level = self.mode.energy_levels[-1]
        states_to_project = [s for s in basis.states if top_level in s.components]
        reference = Gate.from_lindbladian(basis, lindbladian, self.duration, levels_to_project=[top_level], lindbladian_time_independent=False)
        for options in [{'lindbladian_time_independent': False}, {'lindbladian_time_independent': True}, {'lindbladian_commutes_at_later_times': True}]:
            with self.subTest(**options):
                gate = Gate.from_lindbladian(basis, lindbladian, self.duration, states_to_project=states_to_project, **options)
                self.assertEqual(len(gate.basis.states), len(reference.basis.states))
                assert_array_close(gate.process_matrix, reference.process_matrix, rtol=0, atol=1e-6)

    def test_projection_by_overlapping_levels(self):
        """ A state that contains two of the levels to project out is projected out once, so the reduced basis keeps the remaining
            3 of the 8 states: the ground spin level with the three lowest motional levels. """
        basis = StandardBasis([self.spins[0], self.mode])
        _, lindbladian = _red_sideband_lindbladian(basis, self.spins[0], self.spins[0], self.mode, self.coupling_rate, self.decay_rate)
        levels_to_project = [self.spins[0].energy_levels[1], self.mode.energy_levels[-1]]
        gate = Gate.from_lindbladian(basis, lindbladian, self.duration, levels_to_project=levels_to_project, lindbladian_time_independent=True)
        self.assertEqual(len(gate.basis.states), 3)
        self.assertEqual(gate.process_matrix.shape, (9, 9))

    def test_projection_by_states_that_are_not_a_product_raises(self):
        """ Projecting out one state of a product basis leaves a subspace that a StandardBasis cannot represent, so the gate builder
            must raise instead of returning a process matrix that does not match the reduced basis. """
        basis = StandardBasis([self.spins[0], self.mode])
        _, lindbladian = _red_sideband_lindbladian(basis, self.spins[0], self.spins[0], self.mode, self.coupling_rate, self.decay_rate)
        with self.assertRaises(IonSimError):
            Gate.from_lindbladian(basis, lindbladian, self.duration, states_to_project=[basis.states[-1]], lindbladian_time_independent=True)

    def test_tracing_out_motion_matches_partial_trace(self):
        """ The traced-out gate equals Tr_motion[ S(rho x rho_motion) ] with S = exp(L t), computed directly with numpy, for a mode in
            the middle of the basis: the reduced basis keeps the order of the spins. Of the d^2 = 16 columns, only the d(d+1)/2 = 10
            with j >= i are solved; the others are their adjoints. """
        basis = StandardBasis([self.spins[0], self.mode, self.spins[1]])
        _, lindbladian = _red_sideband_lindbladian(basis, self.spins[0], self.spins[1], self.mode, self.coupling_rate, self.decay_rate)
        full_process_matrix = expm(lindbladian.get_matrix(0) * self.duration)
        reference = np.zeros((16, 16), dtype=complex)
        for k in range(16):
            spin_input = np.eye(16)[k].reshape(4, 4).T.reshape(2, 2, 2, 2)  # column-stacked convention; indices (a, b, a', b')
            full_input = np.einsum('abcd,mn->ambcnd', spin_input, self.rho_motion).reshape(16, 16)
            full_output = basis.compute_density_matrix_from_supervector(full_process_matrix @ basis.compute_supervector_from_density_matrix(full_input))
            reference[:, k] = np.einsum('ambcmd->abcd', full_output.reshape(2, 4, 2, 2, 4, 2)).reshape(4, 4).T.flatten()

        with mock.patch.object(State, 'propagate_using_master_equation', autospec=True, side_effect=State.propagate_using_master_equation) as solve:
            gate = Gate.from_lindbladian(basis, lindbladian, self.duration, [self.mode], [self.rho_motion])
        self.assertEqual(solve.call_count, 10)
        self.assertEqual(len(gate.basis.degrees_of_freedom), 2)
        for dof, spin in zip(gate.basis.degrees_of_freedom, self.spins):
            self.assertIs(dof, spin)
        assert_array_close(gate.process_matrix, reference, rtol=0, atol=1e-6)
        self.assertGreater(np.abs(reference - np.eye(16)).max(), 0.1)  # the motion changes the spin dynamics
        self.assertGreater(np.abs(reference.imag).max(), 0.01)  # complex, so a missing conjugate is detected

    def test_from_hamiltonian_density_matrix_is_mixture_of_its_eigenvectors(self):
        """Test that a traced-out density matrix sum_k p_k |u_k><u_k| gives sum_k p_k G(u_k), where G(u) is the gate for the initial
            wavefunction u: a non-diagonal rho with distinct weights (including zero)."""
        basis = StandardBasis([self.spins[0], self.mode])
        hamiltonian, _ = _red_sideband_lindbladian(basis, self.spins[0], self.spins[0], self.mode, self.coupling_rate, self.decay_rate)
        vectors, _ = np.linalg.qr(np.arange(16).reshape(4, 4) + 1j * np.eye(4))  # orthonormal columns, not Fock states
        weights = [0.5, 0.3, 0.2, 0.]
        rho = sum(p * np.outer(u, u.conj()) for p, u in zip(weights, vectors.T))
        expected = sum(p * Gate.from_hamiltonian(basis, hamiltonian, self.duration, [self.mode], [u]).process_matrix
                       for p, u in zip(weights, vectors.T) if p > 0)
        gate = Gate.from_hamiltonian(basis, hamiltonian, self.duration, [self.mode], initial_density_matrices_for_dofs_to_trace_out=[rho])
        assert_array_close(gate.process_matrix, expected, rtol=0, atol=1e-6)

    def test_from_hamiltonian_positional_arguments_as_on_main(self):
        """Test that the density matrices are keyword-only, so a call that passes reduced_basis and the later arguments by position, 
            as on main, still works."""
        basis = StandardBasis([self.spins[0], self.mode])
        hamiltonian, _ = _red_sideband_lindbladian(basis, self.spins[0], self.spins[0], self.mode, self.coupling_rate, self.decay_rate)
        psi_motion = np.eye(4)[1]
        expected = Gate.from_hamiltonian(basis, hamiltonian, self.duration, [self.mode], [psi_motion], ode_solver='solve_ivp')
        gate = Gate.from_hamiltonian(basis, hamiltonian, self.duration, [self.mode], [psi_motion], None, None, None, 'solve_ivp')
        np.testing.assert_array_equal(gate.process_matrix, expected.process_matrix)  # odeintz would differ in the last digits
        with self.assertRaises(TypeError):  # the density matrices cannot be passed by position
            Gate.from_hamiltonian(basis, hamiltonian, self.duration, [self.mode], None, None, None, None, 'solve_ivp', [self.rho_motion])

    def test_tracing_out_errors(self):
        """Test that each inconsistent tracing-out input raises its own error."""
        basis = StandardBasis([self.spins[0], self.mode])
        hamiltonian, lindbladian = _red_sideband_lindbladian(basis, self.spins[0], self.spins[0], self.mode, self.coupling_rate, self.decay_rate)
        non_hermitian = self.rho_motion + 0.1 * np.triu(np.ones((4, 4)), 1)  # eigh would read only its lower triangle
        for message, dofs, density_matrices in [
                ('must be given', [self.mode], None),
                ('Received 2 initial states for 1', [self.mode], [self.rho_motion, self.rho_motion]),
                ('is not in the basis', [self.spins[1]], [np.eye(2)/2]),
                ('more than once', [self.mode, self.mode], [self.rho_motion, self.rho_motion]),
                ('has shape', [self.mode], [self.rho_motion[:2, :2]]),
                ('is not Hermitian', [self.mode], [non_hermitian])]:
            with self.subTest(message=message):
                with self.assertRaisesRegex(IonSimError, message):
                    Gate.from_lindbladian(basis, lindbladian, self.duration, dofs, density_matrices)
                with self.assertRaisesRegex(IonSimError, message):
                    Gate.from_hamiltonian(basis, hamiltonian, self.duration, dofs, initial_density_matrices_for_dofs_to_trace_out=density_matrices)
        with self.assertRaisesRegex(IonSimError, 'not both'):
            Gate.from_hamiltonian(basis, hamiltonian, self.duration, [self.mode], [np.eye(4)[1]], initial_density_matrices_for_dofs_to_trace_out=[self.rho_motion])


if __name__ == '__main__':
    unittest.main()
