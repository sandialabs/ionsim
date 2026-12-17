#***************************************************************************************************
# Copyright 2026 National Technology & Engineering Solutions of Sandia, LLC (NTESS).
# Under the terms of Contract DE-NA0003525 with NTESS, the U.S. Government retains certain rights
# in this software.
# Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except
# in compliance with the License. You may obtain a copy of the License at
# http://www.apache.org/licenses/LICENSE-2.0 or in the LICENSE.md file in the root IonSim directory.
#***************************************************************************************************

import itertools
import tracemalloc
import unittest
from unittest import mock
from dataclasses import replace

import numpy as np
from scipy.linalg import expm

from ionsim.process import Gate, Circuit, Circuit_Process_Matrix_Function, GateProcessMatrixCache
from ionsim.degree_of_freedom import AtomicStructure, MotionalMode
from ionsim.basis import StandardBasis, PauliProductBasis
from ionsim.named_operators import Unitary, Pauli, Fock
from ionsim.noise import Noise
from ionsim.operators import EnergyShiftOperator, CouplingOperator, GeneralOperator
from ionsim.hamiltonian import Hamiltonian
from ionsim.lindbladian import Dissipator, Lindbladian
from ionsim.ionsim_error import IonSimError
from ionsim import config
from ionsim.state import State 
from ionsim.testing import assert_array_close
from ionsim.custom_math import trapz_for_matrix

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
        self.assertAlmostEqual(fidelity, 0.9535335138400007, places=14)

    def test_noisy_theta_gate_process_fidelity(self):
        """Test the process fidelity of the noisy theta gate."""
        fidelity = self.noisy_theta_gate.compute_process_fidelity(self.Sx.process_matrix)
 #<<<<<<< HEAD
 #        # analytic (1 + exp(-sigma^2/2)) / 2 = 0.97592490368; normalized realization weights (Noise.realizations) are 6.8e-9 from it
 #        self.assertAlmostEqual(fidelity, 0.9759249104808633, places=14)
 #=======
        self.assertAlmostEqual(fidelity, 0.9759249104808635, places=14)
#>>>>>>> main

    def test_extra_noisy_gate_process_fidelity(self):
        """Test the process fidelity of the extra noisy gate."""
            #self.basis, self.noisy_phi_gate.process_matrix_function, {'phi': 0, 'theta': np.pi/2}, [self.spin_a], self.theta_noise,
        extra_noisy_gate = Gate.from_process_matrix_function(
            self.basis, self.noisy_phi_gate.process_matrix_function, {'phi': 0, 'theta': np.pi/2}, self.theta_noise,
        )
        fidelity = extra_noisy_gate.compute_process_fidelity(self.Sx.process_matrix)
        self.assertAlmostEqual(fidelity, 0.930617644191573, places=14)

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
        self.assertAlmostEqual(fidelity, 0.930617644191573, places=14)

        # Test computing outcome probabilities 
        outcome_operator = EnergyShiftOperator.from_matrix(self.basis, np.kron(Pauli.projector_1, Pauli.projector_0)) 
        initial_state = State.from_coefficients(self.basis, [1., 0., 0., 0.]) 

        outcome_probability = ramsey.predict_outcome_probabilities(initial_state, [outcome_operator]) 
#<<<<<<< HEAD
        self.assertAlmostEqual(outcome_probability[0], 0.9530090408324356, places = 10)

    def test_circuit_process_matrix_functions(self):
        """ Test the process matrix function of a circuit and derivatives of probability outcomes """ 
        # Circuit-level noise is covered in test_circuit_function_with_circuit_noise
        noisy_R_gate = Gate.from_unitary_function(self.basis, Unitary.R, {'phi': 0, 'theta': np.pi/2}, [self.spin_a], self.phi_noise)

        ramsey_circuit = Circuit.from_gates([noisy_R_gate, noisy_R_gate])

        ## Fixed a bug where a noisy process matrix function would not work with kwargs 
        circuit_pm_function = ramsey_circuit.process_matrix_function 

        # Test outcome probability function  
        outcome_operator = EnergyShiftOperator.from_matrix(self.basis, np.kron(Pauli.projector_1, Pauli.projector_0)) 
        initial_state = State.from_coefficients(self.basis, [1., 0., 0., 0.]) 

        prob_function = ramsey_circuit.build_outcome_probability_function(initial_state, outcome_operator)
        circuit_parameters = {'R__phi' : 0., 'R__theta' : np.pi/2}
        outcome_prob = prob_function(**circuit_parameters)
        self.assertAlmostEqual(outcome_prob, 0.9530090408324356, places = 10)

        # Compute outcome probability using probability function: 
        prob, prob_gradients = circuit_pm_function.gradient(prob_function, wrt = ["R__phi", "R__theta"], **circuit_parameters) 

        ### Test Jacobian functionality: Compute Jacobian when considering more than 1 outcome: 
        outcome_operator2 = EnergyShiftOperator.from_matrix(self.basis, np.kron(Pauli.projector_0, Pauli.projector_0)) 

        probs_function = ramsey_circuit.build_outcome_probabilities_function(initial_state, [outcome_operator, outcome_operator2])

        probs, jacobian = circuit_pm_function.jacobian(probs_function, wrt = ["R__phi", "R__theta"], **circuit_parameters)


    def test_circuit_function_with_circuit_noise(self):
        """ The circuit process matrix function reproduces the circuit's process matrix with gate- and circuit-level noise """
        # Gate-level phi noise (varies gate-to-gate) and circuit-level theta noise (constant within the circuit)
        circuit = Circuit.from_gates([self.noisy_phi_gate, self.noisy_phi_gate], self.theta_noise)
        function_matrix = circuit.process_matrix_function(R__phi = 0., R__theta = np.pi/2)
        np.testing.assert_allclose(function_matrix, circuit.process_matrix, atol=1e-13)

        # Circuit-level theta noise (same displacement for both gates) differs from gate-level theta noise (independent per gate)
        R_gate = Gate.from_unitary_function(self.basis, Unitary.R, {'phi': 0, 'theta': np.pi/2}, [self.spin_a])
        correlated = Circuit.from_gates([R_gate, R_gate], self.theta_noise)
        independent = Circuit.from_gates([self.noisy_theta_gate, self.noisy_theta_gate])
        np.testing.assert_allclose(correlated.process_matrix_function(R__phi = 0., R__theta = np.pi/2), correlated.process_matrix, atol=1e-13)
        self.assertGreater(np.linalg.norm(correlated.process_matrix - independent.process_matrix), 1e-3)

    def test_outcome_probability_derivatives(self):
        """ Finite-difference derivatives of an outcome probability match analytic values """
        R_gate = Gate.from_unitary_function(self.basis, Unitary.R, {'phi': 0.3, 'theta': np.pi/3}, [self.spin_a])
        circuit = Circuit.from_gates([R_gate])
        outcome_operator = EnergyShiftOperator.from_matrix(self.basis, np.kron(Pauli.projector_1, Pauli.projector_0))
        initial_state = State.from_coefficients(self.basis, [1., 0., 0., 0.])
        prob_function = circuit.build_outcome_probability_function(initial_state, outcome_operator)

        # P(spin a in |1>) = sin^2(theta/2), independent of phi
        theta = np.pi/3
        parameters = {'R__phi': 0.3, 'R__theta': theta}
        prob, jacobian, hessian = circuit.process_matrix_function.derivatives(prob_function, wrt=['R__phi', 'R__theta'], order=2, **parameters)
        self.assertAlmostEqual(prob, np.sin(theta/2)**2, places=12)
        self.assertAlmostEqual(jacobian['R__theta'], np.sin(theta)/2., places=9)
        self.assertAlmostEqual(jacobian['R__phi'], 0., places=9)
        self.assertAlmostEqual(hessian['R__theta']['R__theta'], np.cos(theta)/2., places=6)
        self.assertAlmostEqual(hessian['R__phi']['R__theta'], 0., places=6)
        self.assertAlmostEqual(hessian['R__phi']['R__phi'], 0., places=6)

        # gradient / hessian wrappers agree with derivatives()
        _, gradients = circuit.process_matrix_function.gradient(prob_function, wrt=['R__theta'], **parameters)
        self.assertAlmostEqual(gradients['R__theta'], np.sin(theta)/2., places=9)

    def test_gate_cache(self):
        """ Caching gate process matrices does not change results and avoids repeated gate evaluations """
        # Two distinct gate functions: perturbing a parameter of one should reuse the cached matrix of the other
        def Rz(angle: float):
            return np.diag([np.exp(-0.5j*angle), np.exp(0.5j*angle)])
        z_gate = Gate.from_unitary_function(self.basis, Rz, {'angle': 0.2}, [self.spin_a])
        ramsey_circuit = Circuit.from_gates([self.noisy_phi_gate, z_gate, self.noisy_phi_gate])
        function = ramsey_circuit.process_matrix_function
        outcome_operators = [EnergyShiftOperator.from_matrix(self.basis, np.kron(Pauli.projector_1, Pauli.projector_0)),
                             EnergyShiftOperator.from_matrix(self.basis, np.kron(Pauli.projector_0, Pauli.projector_0))]
        initial_state = State.from_coefficients(self.basis, [1., 0., 0., 0.])
        probs_function = ramsey_circuit.build_outcome_probabilities_function(initial_state, outcome_operators)
        parameters = {'R__phi': 0.1, 'R__theta': np.pi/2, 'Rz__angle': 0.2}
        wrt = ['R__phi', 'R__theta', 'Rz__angle']

        _, jac_cached, hess_cached = function.derivatives(probs_function, wrt=wrt, **parameters)
        self.assertGreater(function.cache_hits, 0)

        function.cache_size = 0
        function.clear_cache()
        _, jac, hess = function.derivatives(probs_function, wrt=wrt, **parameters)
        self.assertEqual(function.cache_hits, 0)
        for name in jac:
            np.testing.assert_array_equal(jac[name], jac_cached[name])
            for other in jac:
                np.testing.assert_array_equal(hess[name][other], hess_cached[name][other])


    def test_circuit_function_labels_and_shared_parameters(self):
        """ Gate labels give independent parameters to one function; parameter_names shares parameters, including non-identifier names """
        def rotation(theta: float):
            return np.kron(Unitary.R(0., theta), Unitary.R(0., theta).conj())

        # The same function under two labels: independent parameters
        independent = Circuit_Process_Matrix_Function([rotation, rotation], separator='.', gate_labels=['Rx:0', 'Rx:1'])
        self.assertEqual(independent.parameter_names, ['Rx:0.theta', 'Rx:1.theta'])
        self.assertFalse(hasattr(independent, '__signature__'))   # names are not Python identifiers
        np.testing.assert_allclose(independent(**{'Rx:0.theta': 0.3, 'Rx:1.theta': 0.5}), rotation(0.3) @ rotation(0.5))

        # Shared: both arguments fed by one parameter
        shared = Circuit_Process_Matrix_Function([rotation, rotation], separator='.', gate_labels=['Rx:0', 'Rx:1'],
                        parameter_names={'Rx:0.theta': 'shared:theta', 'Rx:1.theta': 'shared:theta'})
        self.assertEqual(shared.parameter_names, ['shared:theta'])
        np.testing.assert_allclose(shared(**{'shared:theta': 0.4}), rotation(0.4) @ rotation(0.4))

        # Derivative with respect to the shared parameter is the sum of the partials
        element = lambda **kw: np.real(shared(**kw)[0, 0])
        element_independent = lambda **kw: np.real(independent(**kw)[0, 0])
        _, d_shared = shared.gradient(element, wrt=['shared:theta'], **{'shared:theta': 0.4})
        _, d_indep = independent.gradient(element_independent, wrt=['Rx:0.theta', 'Rx:1.theta'], **{'Rx:0.theta': 0.4, 'Rx:1.theta': 0.4})
        self.assertAlmostEqual(d_shared['shared:theta'], d_indep['Rx:0.theta'] + d_indep['Rx:1.theta'], places=9)

        with self.assertRaises(ValueError):
            Circuit_Process_Matrix_Function([rotation], gate_labels=['Rx:0'], parameter_names={'Rx:0__phi': 'x'})
        with self.assertRaises(TypeError):
            shared(**{'Rx:0.theta': 0.4})

    def test_shared_gate_cache(self):
        """ A cache shared by two circuit functions reuses gate evaluations across circuits """
        calls = []
        def rotation(theta: float):
            calls.append(theta)
            return np.kron(Unitary.R(0., theta), Unitary.R(0., theta).conj())
        cache = GateProcessMatrixCache()
        first = Circuit_Process_Matrix_Function([rotation], gate_cache=cache)
        second = Circuit_Process_Matrix_Function([rotation, rotation, rotation], gate_cache=cache)
        first(rotation__theta=0.2)
        second(rotation__theta=0.2)
        self.assertEqual(len(calls), 1)
        self.assertEqual(cache.hits, 1)

    def test_circuit_noise_sensitivity(self):
        """ Sensitivities to the parameters of a circuit-level noise distribution, compared to analytic results """
        # R(theta) on spin a with Gaussian circuit-level noise on theta: P(1) = (1 - cos(theta) exp(-sigma^2/2)) / 2
        theta, sigma = 1.1, np.pi/10
        noise = Noise.from_named_pdf('theta', 'gaussian', {'standard_deviation': sigma}, np.linspace(-8, 8, 161),
                                     domain_scale_parameter='standard_deviation')
        circuit = Circuit.from_gates([Gate.from_unitary_function(self.basis, Unitary.R, {'phi': 0., 'theta': theta}, [self.spin_a])], noise)
        function = circuit.process_matrix_function
        name = 'theta_noise_standard_deviation'
        self.assertEqual(function.parameter_names, ['R__phi', 'R__theta', name])

        outcome_operator = EnergyShiftOperator.from_matrix(self.basis, np.kron(Pauli.projector_1, Pauli.projector_0))
        initial_state = State.from_coefficients(self.basis, [1., 0., 0., 0.])
        probability = circuit.build_outcome_probability_function(initial_state, outcome_operator)
        P, jacobian, hessian = function.derivatives(probability, wrt=['R__theta', name], **{'R__phi': 0., 'R__theta': theta, name: sigma})

        decay = np.exp(-sigma**2/2)
        self.assertAlmostEqual(P, (1 - np.cos(theta)*decay)/2, places=12)
        self.assertAlmostEqual(jacobian[name], sigma*np.cos(theta)*decay/2, places=9)
        self.assertAlmostEqual(jacobian['R__theta'], np.sin(theta)*decay/2, places=9)
        self.assertAlmostEqual(hessian[name][name], np.cos(theta)*decay*(1 - sigma**2)/2, places=6)
        self.assertAlmostEqual(hessian['R__theta'][name], -sigma*np.sin(theta)*decay/2, places=6)

        # Defaults reproduce the circuit's process matrix; the noise parameter can be renamed (e.g. GST-style names)
        np.testing.assert_allclose(function(R__phi=0., R__theta=theta), circuit.process_matrix, atol=1e-14)
        renamed = Circuit.from_gates([Gate.from_unitary_function(self.basis, Unitary.R, {'phi': 0., 'theta': theta}, [self.spin_a])], noise,
                                     parameter_names={name: 'shared:theta_noise_strength'})
        self.assertIn('shared:theta_noise_strength', renamed.process_matrix_function.parameter_names)

    def test_ramsey_circuit_process_matrix_function(self):
        """ A circuit with a fixed gate, gate-level phi noise, and circuit-level theta noise has a process matrix function whose
            noise sensitivity agrees with rebuilding the circuit at a different noise strength """
        xs = np.linspace(-np.pi, np.pi, 21)
        def ramsey(theta_noise):
            return Circuit.from_gates([Gate.from_unitary(self.basis, Unitary.sqrtX, [self.spin_a]),
                                       Gate.from_unitary_function(self.basis, Unitary.R, {'phi': 0, 'theta': np.pi/2}, [self.spin_a], self.phi_noise)],
                                      theta_noise)
        circuit = ramsey(self.theta_noise)
        function = circuit.process_matrix_function
        name = 'theta_noise_standard_deviation'
        self.assertEqual(function.parameter_names, ['R__phi', 'R__theta', name])   # the fixed sqrtX gate has no parameters
        np.testing.assert_allclose(function(R__phi=0., R__theta=np.pi/2), circuit.process_matrix, atol=1e-14)

        outcome_operator = EnergyShiftOperator.from_matrix(self.basis, np.kron(Pauli.projector_1, Pauli.projector_0))
        initial_state = State.from_coefficients(self.basis, [1., 0., 0., 0.])
        probability = circuit.build_outcome_probability_function(initial_state, outcome_operator)
        _, gradient = function.gradient(probability, wrt=[name], R__phi=0., R__theta=np.pi/2, **{name: np.pi/10})

        h = 1e-5
        def rebuilt(sigma):
            noise = Noise.from_named_pdf('theta', 'gaussian', {'standard_deviation': sigma}, xs)
            return ramsey(noise).predict_outcome_probabilities(initial_state, [outcome_operator])[0]
        self.assertAlmostEqual(gradient[name], (rebuilt(np.pi/10 + h) - rebuilt(np.pi/10 - h)) / (2*h), places=8)

    def test_gates_from_hamiltonian_and_lindbladian_functions(self):
        """ Gates built from Hamiltonian / Lindbladian functions, without and with gate-level noise """
        spin = AtomicStructure.from_species(species='171Yb+', term_symbols=['S1/2'], level_names=['S1/2,0,0', 'S1/2,1,0'])
        basis = StandardBasis([spin])
        omega = spin.energy_levels[1].energy - spin.energy_levels[0].energy
        def hamiltonian(rabi_rate: float):
            return Hamiltonian(basis, [CouplingOperator.from_matrix(basis, rabi_rate/2*Pauli.plus, omega, None)], [-state.energy for state in basis.states])
        def lindbladian(rabi_rate: float):
            return Lindbladian(hamiltonian(rabi_rate), Dissipator(basis, [CouplingOperator.from_matrix(basis, 0.*Pauli.X, 0)], [0, 0]))
        duration, rabi_rate = 1e-6, 2*np.pi*1e5
        noise = Noise.from_named_pdf('rabi_rate', 'gaussian', {'standard_deviation': 2*np.pi*1e3}, np.linspace(-4, 4, 41),
                                     domain_scale_parameter='standard_deviation')

        gate = Gate.from_lindbladian_function(basis, lindbladian, duration, {'rabi_rate': rabi_rate}, lindbladian_time_independent=True)
        reference = Gate.from_lindbladian(basis, lindbladian(rabi_rate), duration, lindbladian_time_independent=True)
        np.testing.assert_allclose(gate.process_matrix, reference.process_matrix, atol=1e-12)

        noisy = Gate.from_lindbladian_function(basis, lindbladian, duration, {'rabi_rate': rabi_rate}, noise=noise, lindbladian_time_independent=True)
        averaged = noise.average(lambda x: Gate.from_lindbladian(basis, lindbladian(rabi_rate + x), duration, lindbladian_time_independent=True).process_matrix)
        np.testing.assert_allclose(noisy.process_matrix, averaged, atol=1e-12)
        # rotation-angle noise sigma_theta = 2 pi 1e3 * 1e-6 = 6.3e-3 rad dephases by ~sigma_theta^2 / 2 ~ 2e-5 (normalized weights;
        # unnormalized trapezoid weights on +-4 sigma also lost 6e-5 of the weight)
        self.assertGreater(np.linalg.norm(noisy.process_matrix - gate.process_matrix), 1e-5)

        h_gate = Gate.from_hamiltonian_function(basis, hamiltonian, duration, {'rabi_rate': rabi_rate}, [spin])
        h_reference = Gate.from_hamiltonian(basis, hamiltonian(rabi_rate), duration)
        np.testing.assert_allclose(h_gate.process_matrix, h_reference.process_matrix, atol=1e-10)
        np.testing.assert_allclose(h_gate.process_matrix, gate.process_matrix, atol=1e-6)   # same unitary dynamics
#=======
        self.assertAlmostEqual(outcome_probability[0], 0.9530090408324354, places = 10)

    def test_circuit_noise_is_shared_by_gates(self):
        """Circuit noise offsets every noisy gate by the same value, then averages the composed circuit
        (the normalized trapezoid rule over products of gates evaluated at the same offset). Gates without the parameter
        are fixed."""
        gates = [
            Gate.from_unitary_function(self.basis, Unitary.R, {'phi': 0.3, 'theta': np.pi/2}, [self.spin_a]),
            Gate.from_unitary(self.basis, Unitary.sqrtX, [self.spin_b]),
            Gate.from_unitary_function(self.basis, Unitary.MS, {'phi': 0., 'theta': np.pi/2}, [self.spin_b, self.spin_a]),
        ]
        noise = self.theta_noise
        circuit = Circuit.from_gates(gates, noise)

        def product(x):
            process_matrix = np.eye(16, dtype=complex)
            for gate in gates:
                if gate.process_matrix_function is None:
                    process_matrix = gate.process_matrix @ process_matrix
                else:
                    parameters = {**gate.parameters, 'theta': gate.parameters['theta'] + x}
                    process_matrix = gate.process_matrix_function(**parameters) @ process_matrix
            return process_matrix
        xs = noise.domain_arguments
        pdf = np.array([noise.probability_density_function(x) for x in xs])
        expected = trapz_for_matrix(np.array([p * product(x) for p, x in zip(pdf, xs)]), xs) / np.trapezoid(pdf, xs)
        assert_array_close(circuit.process_matrix, expected)

    def test_noisy_circuit_preserves_trace(self):
        """Averaging unitary gates over noise on a truncated grid gives trace-preserving gates and circuits."""
        gates = [Gate.from_unitary_function(self.basis, Unitary.R, {'phi': 0.3, 'theta': np.pi/2}, [self.spin_a]),
                 Gate.from_unitary_function(self.basis, Unitary.MS, {'phi': 0., 'theta': np.pi/2}, [self.spin_a, self.spin_b])]
        noise = Noise.from_named_pdf('theta', 'gaussian', {'standard_deviation': 0.05}, np.linspace(-0.15, 0.15, 31))
        trace = np.eye(4).reshape(-1)  # vec(I): the trace of a column-stacked density matrix is trace @ vec(rho)
        assert_array_close(trace @ Circuit.from_gates(gates, noise).process_matrix, trace)
        noisy_gate = Gate.from_unitary_function(self.basis, Unitary.R, {'phi': 0.3, 'theta': np.pi/2}, [self.spin_a], noise)
        assert_array_close(trace @ noisy_gate.process_matrix, trace)

    def test_qubit_outcome_probabilities(self):
        """Outcome probabilities equal those from computational-basis projectors, from |0...0> by default or from a given
        (here mixed) initial state, with qubit 0 as the most significant bit."""
        spins = [AtomicStructure.from_species(species='171Yb+', term_symbols=['S1/2'], level_names=['S1/2,0,0', 'S1/2,1,0'])
                 for _ in range(3)]
        basis = StandardBasis(spins)
        rng = np.random.default_rng(0)
        gates = [Gate.from_unitary(basis, Unitary.R(rng.uniform(0, 2*np.pi), rng.uniform(0, np.pi)), [spins[k % 3]])
                 for k in range(5)]
        gates += [Gate.from_unitary(basis, Unitary.CNOT, [spins[0], spins[2]]),
                  Gate.from_unitary(basis, Unitary.MS(0.4, np.pi/2), [spins[2], spins[1]])]
        circuit = Circuit.from_gates(gates)

        projectors = [Pauli.projector_0, Pauli.projector_1]
        outcome_operators = [EnergyShiftOperator.from_matrix(basis, np.kron(np.kron(projectors[b0], projectors[b1]), projectors[b2]))
                             for b0, b1, b2 in itertools.product([0, 1], repeat=3)]  # qubit 0 is the left-most factor
        mixed_state = State.from_density_matrix(basis, np.diag(rng.dirichlet(np.ones(8))).astype(complex))
        for label, initial_state in [('default |000>', None), ('mixed', mixed_state)]:
            with self.subTest(label):
                reference_state = State.from_coefficients(basis, np.eye(8)[0]) if initial_state is None else initial_state
                expected = circuit.predict_outcome_probabilities(reference_state, outcome_operators)
                probabilities = circuit.compute_qubit_outcome_probabilities(initial_state)
                assert_array_close(probabilities, expected)
                self.assertEqual(probabilities.dtype, float)

        # Readable check of the bit ordering, on a Gate (also a Process): X on qubit 0 gives |100>, outcome 4
        assert_array_close(Gate.from_unitary(basis, Unitary.X, [spins[0]]).compute_qubit_outcome_probabilities(), np.eye(8)[4])

    def test_basis_state_probabilities_and_errors(self):
        """Basis-state probabilities work for any StandardBasis; the qubit version needs two-level degrees of freedom,
        and both need a StandardBasis and an initial state in the process's basis."""
        mixed_basis = StandardBasis([self.spin_a, self.spin_c])  # a qubit and a three-level atom
        gate = Gate.from_unitary(mixed_basis, Unitary.X, [self.spin_a])
        assert_array_close(gate.compute_basis_state_probabilities(), np.eye(6)[3])  # |0,0> -> |1,0>, index 1*3 + 0

        other_basis = StandardBasis([self.spin_a, self.spin_b])
        cases = [('three-level degree of freedom', gate, None),
                 ('Pauli basis', self.Sx.convert_to_pauli_basis(), None),
                 ('initial state in another basis', self.Sx, State.from_coefficients(other_basis, np.eye(4)[0]))]
        for label, process, initial_state in cases:
            with self.subTest(label):
                with self.assertRaises(IonSimError):
                    process.compute_qubit_outcome_probabilities(initial_state)

    def test_circuit_noise_memory(self):
        """Averaging a noisy circuit holds a few process matrices at a time, not one per gate per domain argument."""
        spins = [AtomicStructure.from_species(species='171Yb+', term_symbols=['S1/2'], level_names=['S1/2,0,0', 'S1/2,1,0'])
                 for _ in range(4)]
        basis = StandardBasis(spins)
        gates = [Gate.from_unitary_function(basis, Unitary.R, {'phi': 0.1*k, 'theta': np.pi/2}, [spins[k % 4]])
                 for k in range(10)]
        matrix_size = gates[0].process_matrix.nbytes
        tracemalloc.start()
        try:
            Circuit.from_gates(gates, self.theta_noise)  # 10 noisy gates x 21 domain arguments
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        self.assertLess(peak, 10 * matrix_size)
#>>>>>>> main

    def test_pauli_transfer_matrix_computations(self):
        noisy_gate = self.noisy_phi_gate
        noisy_gate_pauli = noisy_gate.convert_to_pauli_basis()
        Sx_pauli = self.Sx.convert_to_pauli_basis()

        fidelity = noisy_gate_pauli.compute_process_fidelity(Sx_pauli.process_matrix)
        self.assertAlmostEqual(fidelity, 0.9535335138400007, places=14)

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


def _lindbladian_cap(states: int):
    """ Set the largest basis for which Gate.from_lindbladian uses the matrix exponential; 0 makes it solve the master equation. """
    return mock.patch.object(config, 'MAX_STATES_FOR_DEFAULT_LINDBLADIAN_EXPONENTIAL', states)

def _hamiltonian_cap(states: int):
    """ Set the largest basis for which Gate.from_hamiltonian uses the matrix exponential; 0 makes it solve the Schrodinger equation. """
    return mock.patch.object(config, 'MAX_STATES_FOR_DEFAULT_HAMILTONIAN_EXPONENTIAL', states)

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
        """Test that both matrix-exponential paths agree with the master-equation path: the default for a small time-independent
            Lindbladian, and lindbladian_commutes_at_later_times, which also applies when tracing out."""
        mode = MotionalMode.from_frequency(frequency=2*np.pi * 3e6, fock_dimension=2)  # small, since all 16 columns are solved
        basis = StandardBasis([self.spins[0], mode])
        _, lindbladian = _red_sideband_lindbladian(basis, self.spins[0], self.spins[0], mode, self.coupling_rate, self.decay_rate)
        rho_motion = np.array([[0.7, 0.3j], [-0.3j, 0.3]])
        tracing_out = {'dofs_to_trace_out': [mode], 'initial_density_matrices_for_dofs_to_trace_out': [rho_motion]}
        integrated = {'lindbladian_commutes_at_later_times': True}
        for traced, options in [({}, {}), ({}, integrated), (tracing_out, integrated)]:
            with self.subTest(tracing_out=bool(traced), **options):
                with _lindbladian_cap(0):
                    gate = Gate.from_lindbladian(basis, lindbladian, self.duration, **traced)
                with mock.patch.object(State, 'propagate_using_master_equation') as solve:
                    fast_gate = Gate.from_lindbladian(basis, lindbladian, self.duration, **traced, **options)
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
        with _lindbladian_cap(0):
            reference = Gate.from_lindbladian(basis, dense, self.duration)
        for label, cap, options in [('matrix exponential', config.MAX_STATES_FOR_DEFAULT_LINDBLADIAN_EXPONENTIAL, {}), ('master equation', 0, {}),
                                    ('integrated Lindbladian', 0, {'lindbladian_commutes_at_later_times': True})]:
            with self.subTest(label), _lindbladian_cap(cap):
                gate = Gate.from_lindbladian(basis, sparse, self.duration, **options)
                assert_array_close(gate.process_matrix, reference.process_matrix, rtol=0, atol=1e-6)

    def test_default_is_matrix_exponential_for_small_time_independent_gates(self):
        """ For a time-independent Lindbladian on few states, the default gate is the matrix-exponential gate: it solves no ODE and
            matches the master equation. """
        basis = StandardBasis([self.spins[0], self.mode])
        _, lindbladian = _red_sideband_lindbladian(basis, self.spins[0], self.spins[0], self.mode, self.coupling_rate, self.decay_rate)
        self.assertTrue(lindbladian.is_time_independent)
        with _lindbladian_cap(0):
            master = Gate.from_lindbladian(basis, lindbladian, self.duration)
        with mock.patch.object(State, 'propagate_using_master_equation') as solve:
            default = Gate.from_lindbladian(basis, lindbladian, self.duration)
        solve.assert_not_called()
        assert_array_close(default.process_matrix, master.process_matrix, rtol=0, atol=1e-6)

    def test_default_solves_master_equation_above_the_size_cap_or_when_tracing_out(self):
        """ Above MAX_STATES_FOR_DEFAULT_LINDBLADIAN_EXPONENTIAL states, or when a DoF is traced out, a time-independent Lindbladian is solved by
            the master equation. """
        basis = StandardBasis([self.spins[0], self.mode])
        _, lindbladian = _red_sideband_lindbladian(basis, self.spins[0], self.spins[0], self.mode, self.coupling_rate, self.decay_rate)
        tracing_out = {'dofs_to_trace_out': [self.mode], 'initial_density_matrices_for_dofs_to_trace_out': [self.rho_motion]}
        for cap, options in [(4, {}), (config.MAX_STATES_FOR_DEFAULT_LINDBLADIAN_EXPONENTIAL, tracing_out)]:
            with self.subTest(cap=cap, tracing_out=bool(options)), _lindbladian_cap(cap):
                with mock.patch.object(State, 'propagate_using_master_equation', autospec=True, side_effect=State.propagate_using_master_equation) as solve:
                    Gate.from_lindbladian(basis, lindbladian, self.duration, **options)
                self.assertGreater(solve.call_count, 0)

    def test_lindbladian_time_independent_flag(self):
        """ lindbladian_time_independent (used by the GST gate models): True uses the matrix exponential even above the size cap,
            False always solves the master equation, None is the default choice; all give the same gate. True with tracing out
            raises. from_lindbladian_function passes the flag on. """
        basis = StandardBasis([self.spins[0], self.mode])
        _, lindbladian = _red_sideband_lindbladian(basis, self.spins[0], self.spins[0], self.mode, self.coupling_rate, self.decay_rate)
        with _lindbladian_cap(0):
            reference = Gate.from_lindbladian(basis, lindbladian, self.duration)
            with mock.patch.object(State, 'propagate_using_master_equation') as solve:
                forced = Gate.from_lindbladian(basis, lindbladian, self.duration, lindbladian_time_independent=True)
            solve.assert_not_called()
        assert_array_close(forced.process_matrix, reference.process_matrix, rtol=0, atol=1e-6)
        with mock.patch.object(State, 'propagate_using_master_equation', autospec=True,
                               side_effect=State.propagate_using_master_equation) as solve:
            solved = Gate.from_lindbladian(basis, lindbladian, self.duration, lindbladian_time_independent=False)
        self.assertGreater(solve.call_count, 0)
        assert_array_close(solved.process_matrix, reference.process_matrix, rtol=0, atol=1e-6)
        with self.assertRaises(IonSimError):
            Gate.from_lindbladian(basis, lindbladian, self.duration, lindbladian_time_independent=True,
                                  dofs_to_trace_out=[self.mode], initial_density_matrices_for_dofs_to_trace_out=[self.rho_motion])

        def lindbladian_function(coupling_rate):
            return _red_sideband_lindbladian(basis, self.spins[0], self.spins[0], self.mode, coupling_rate, self.decay_rate)[1]
        with _lindbladian_cap(0), mock.patch.object(State, 'propagate_using_master_equation') as solve:
            gate = Gate.from_lindbladian_function(basis, lindbladian_function, self.duration, {'coupling_rate': self.coupling_rate},
                                                  lindbladian_time_independent=True)
        solve.assert_not_called()
        assert_array_close(gate.process_matrix, reference.process_matrix, rtol=0, atol=1e-6)

    def test_zero_strength_dissipator(self):
        """ A Lindblad operator built from a zero matrix (a noise model evaluated at zero noise strength, as GST fits do) has no
            elements; the Lindbladian is still time independent and the gate equals the one without the dissipator. """
        basis = StandardBasis([self.spins[0]])
        frame = [-state.energy for state in basis.states]
        rabi = 2*np.pi * 50e3
        hamiltonian = Hamiltonian(basis, [CouplingOperator.from_matrix(basis, rabi / 2 * Pauli.plus, 0.)], [0., 0.], sparse=False)
        zero_noise = Dissipator(basis, [CouplingOperator.from_matrix(basis, 0. * Pauli.X, 0.)], [0., 0.])
        with_zero = Lindbladian(hamiltonian=hamiltonian, dissipator=zero_noise)
        self.assertTrue(with_zero.is_time_independent)
        gate = Gate.from_lindbladian(basis, with_zero, 5e-6)
        reference = Gate.from_lindbladian(basis, Lindbladian(hamiltonian=hamiltonian, dissipator=None), 5e-6)
        assert_array_close(gate.process_matrix, reference.process_matrix, rtol=0, atol=1e-12)

    def test_time_dependent_lindbladian_solves_master_equation_by_default(self):
        """ A modulated coupling makes the Lindbladian time dependent, so the gate is built by solving the master equation. """
        basis = StandardBasis([self.spins[0], self.mode])
        hamiltonian, lindbladian = _red_sideband_lindbladian(basis, self.spins[0], self.spins[0], self.mode, self.coupling_rate, self.decay_rate)
        modulated_operators = [replace(op, modulation_function=lambda t: 1. + 0.5 * np.cos(2 * np.pi * 1e4 * t)) for op in hamiltonian.operators]
        modulated = Lindbladian(hamiltonian=Hamiltonian(basis, modulated_operators, hamiltonian.rotating_frame_energies, sparse=False),
                                dissipator=lindbladian.dissipator)
        self.assertFalse(modulated.is_time_independent)
        with mock.patch.object(State, 'propagate_using_master_equation', autospec=True, side_effect=State.propagate_using_master_equation) as solve:
            Gate.from_lindbladian(basis, modulated, self.duration)
        self.assertGreater(solve.call_count, 0)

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
                    with _hamiltonian_cap(0):
                        schrodinger = Gate.from_hamiltonian(basis, hamiltonian, self.duration, **options)
                    with mock.patch.object(State, 'propagate_using_schrodinger_equation') as solve:
                        default = Gate.from_hamiltonian(basis, hamiltonian, self.duration, **options)
                    solve.assert_not_called()
                    assert_array_close(default.process_matrix, schrodinger.process_matrix, rtol=0, atol=1e-6)

    def test_from_hamiltonian_default_solves_schrodinger_equation_otherwise(self):
        """ Test that the gate is built by solving the Schrodinger equation above MAX_STATES_FOR_DEFAULT_HAMILTONIAN_EXPONENTIAL states or for
            a time-dependent Hamiltonian. """
        basis = StandardBasis([self.spins[0], self.mode])
        hamiltonian, _ = _red_sideband_lindbladian(basis, self.spins[0], self.spins[0], self.mode, self.coupling_rate, self.decay_rate)
        modulated = Hamiltonian(basis, [replace(op, modulation_function=lambda t: 1. + 0.5 * np.cos(2 * np.pi * 1e4 * t)) for op in hamiltonian.operators],
                                hamiltonian.rotating_frame_energies, sparse=False)
        self.assertFalse(modulated.is_time_independent)
        for label, H, cap in [('above the cap', hamiltonian, 4), ('time dependent', modulated, config.MAX_STATES_FOR_DEFAULT_HAMILTONIAN_EXPONENTIAL)]:
            with self.subTest(label), _hamiltonian_cap(cap):
                with mock.patch.object(State, 'propagate_using_schrodinger_equation', autospec=True, side_effect=State.propagate_using_schrodinger_equation) as solve:
                    Gate.from_hamiltonian(basis, H, self.duration)
                self.assertGreater(solve.call_count, 0)

    def test_projection_by_states_of_whole_levels_matches_levels(self):
        """ States that make up whole levels project onto the same product basis as those levels, on the master equation and on both
            matrix-exponential paths. """
        basis = StandardBasis([self.spins[0], self.mode])
        _, lindbladian = _red_sideband_lindbladian(basis, self.spins[0], self.spins[0], self.mode, self.coupling_rate, self.decay_rate)
        top_level = self.mode.energy_levels[-1]
        states_to_project = [s for s in basis.states if top_level in s.components]
        with _lindbladian_cap(0):
            reference = Gate.from_lindbladian(basis, lindbladian, self.duration, levels_to_project=[top_level])
        for label, cap, options in [('master equation', 0, {}), ('matrix exponential', config.MAX_STATES_FOR_DEFAULT_LINDBLADIAN_EXPONENTIAL, {}),
                                    ('integrated Lindbladian', 0, {'lindbladian_commutes_at_later_times': True})]:
            with self.subTest(label), _lindbladian_cap(cap):
                gate = Gate.from_lindbladian(basis, lindbladian, self.duration, states_to_project=states_to_project, **options)
                self.assertEqual(len(gate.basis.states), len(reference.basis.states))
                assert_array_close(gate.process_matrix, reference.process_matrix, rtol=0, atol=1e-6)

    def test_projection_by_overlapping_levels(self):
        """ A state that contains two of the levels to project out is projected out once, so the reduced basis keeps the remaining
            3 of the 8 states: the ground spin level with the three lowest motional levels. """
        basis = StandardBasis([self.spins[0], self.mode])
        _, lindbladian = _red_sideband_lindbladian(basis, self.spins[0], self.spins[0], self.mode, self.coupling_rate, self.decay_rate)
        levels_to_project = [self.spins[0].energy_levels[1], self.mode.energy_levels[-1]]
        gate = Gate.from_lindbladian(basis, lindbladian, self.duration, levels_to_project=levels_to_project)
        self.assertEqual(len(gate.basis.states), 3)
        self.assertEqual(gate.process_matrix.shape, (9, 9))

    def test_projection_by_states_that_are_not_a_product_raises(self):
        """ Projecting out one state of a product basis leaves a subspace that a StandardBasis cannot represent, so the gate builder
            must raise instead of returning a process matrix that does not match the reduced basis. """
        basis = StandardBasis([self.spins[0], self.mode])
        _, lindbladian = _red_sideband_lindbladian(basis, self.spins[0], self.spins[0], self.mode, self.coupling_rate, self.decay_rate)
        with self.assertRaises(IonSimError):
            Gate.from_lindbladian(basis, lindbladian, self.duration, states_to_project=[basis.states[-1]])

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
