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
from ionsim.degree_of_freedom import AtomicStructure, MotionalMode
from ionsim.energy_level import EnergyEigenstate
from ionsim.basis import StandardBasis, ZPauliBasis, XPauliBasis, PauliProductBasis
from scipy.sparse import csr_matrix, issparse
from ionsim.named_operators import Pauli
from ionsim.ionsim_error import IonSimError
from ionsim.process import Gate
from ionsim.testing import assert_array_close

class TestBasis(unittest.TestCase):

    def setUp(self):
        """Set up the necessary objects for testing."""
        self.spin_a = AtomicStructure.from_species(species='171Yb+', term_symbols=['S1/2'], level_names=['S1/2,0,0', 'S1/2,1,0'], level_aliases=['0', '1'])
        self.spin_b = AtomicStructure.from_species(species='171Yb+', term_symbols=['S1/2'], level_names=['S1/2,0,0', 'S1/2,1,0'], level_aliases=['0', '1'])
        self.spin_c = AtomicStructure.from_species(species='171Yb+', term_symbols=['S1/2','P1/2'], level_names=['S1/2,0,0', 'S1/2,1,0', 'P1/2,1,0'], level_aliases=['0', '1', 'R'])
        self.spin_d = AtomicStructure.from_species(species='171Yb+', term_symbols=['S1/2','P1/2'], level_names=['S1/2,0,0', 'S1/2,1,0', 'P1/2,1,0'], level_aliases=['0', '1', 'R'])
        self.mode_0 = MotionalMode.from_frequency(frequency=3e6*2*np.pi, fock_dimension=3, level_aliases = ['Mode 0, n = ' + str(n) for n in range(3)])
        self.mode_1 = MotionalMode.from_frequency(frequency=4e6*2*np.pi, fock_dimension=2, level_aliases = ['Mode 1, n = ' + str(n) for n in range(2)])

    def test_spin_basis_states(self):
        """Test the states of the spin basis."""
        spin_basis = StandardBasis([self.spin_a, self.spin_b])
        expected_states = [
            'S1/2,0,0 : S1/2,0,0',
            'S1/2,0,0 : S1/2,1,0',
            'S1/2,1,0 : S1/2,0,0',
            'S1/2,1,0 : S1/2,1,0'
        ]
        actual_states = [state.name for state in spin_basis.states]
        self.assertEqual(actual_states, expected_states)

        expected_aliases = ['00', '01', '10', '11']
        actual_aliases = [state.alias() for state in spin_basis.states]

        # Test aliases for spin basis states 
        self.assertEqual(expected_aliases, actual_aliases)

    def test_motional_basis_states(self):
        """Test the states of the motional basis."""
        motional_basis = StandardBasis([self.mode_0, self.mode_1])
        expected_states = [
            '0 : 0',
            '0 : 1',
            '1 : 0',
            '1 : 1',
            '2 : 0',
            '2 : 1'
        ]
        actual_states = [state.name for state in motional_basis.states]
        self.assertEqual(actual_states, expected_states)

        # Test alias for motional basis state 
        self.assertEqual(motional_basis.states[4].alias('; '), 'Mode 0, n = 2; Mode 1, n = 0') 

    def test_full_basis_states(self):
        """Test the states of the full basis."""
        full_basis = StandardBasis([self.spin_a, self.spin_b, self.mode_0, self.mode_1])
        expected_states = [
            'S1/2,0,0 : S1/2,0,0 : 0 : 0',
            'S1/2,0,0 : S1/2,0,0 : 0 : 1',
            'S1/2,0,0 : S1/2,0,0 : 1 : 0',
            'S1/2,0,0 : S1/2,0,0 : 1 : 1',
            'S1/2,0,0 : S1/2,0,0 : 2 : 0',
            'S1/2,0,0 : S1/2,0,0 : 2 : 1',
            'S1/2,0,0 : S1/2,1,0 : 0 : 0',
            'S1/2,0,0 : S1/2,1,0 : 0 : 1',
            'S1/2,0,0 : S1/2,1,0 : 1 : 0',
            'S1/2,0,0 : S1/2,1,0 : 1 : 1',
            'S1/2,0,0 : S1/2,1,0 : 2 : 0',
            'S1/2,0,0 : S1/2,1,0 : 2 : 1',
            'S1/2,1,0 : S1/2,0,0 : 0 : 0',
            'S1/2,1,0 : S1/2,0,0 : 0 : 1',
            'S1/2,1,0 : S1/2,0,0 : 1 : 0',
            'S1/2,1,0 : S1/2,0,0 : 1 : 1',
            'S1/2,1,0 : S1/2,0,0 : 2 : 0',
            'S1/2,1,0 : S1/2,0,0 : 2 : 1',
            'S1/2,1,0 : S1/2,1,0 : 0 : 0',
            'S1/2,1,0 : S1/2,1,0 : 0 : 1',
            'S1/2,1,0 : S1/2,1,0 : 1 : 0',
            'S1/2,1,0 : S1/2,1,0 : 1 : 1',
            'S1/2,1,0 : S1/2,1,0 : 2 : 0',
            'S1/2,1,0 : S1/2,1,0 : 2 : 1'
        ]
        actual_states = [state.name for state in full_basis.states]
        self.assertEqual(actual_states, expected_states)
        # Test alias for full basis state 
        self.assertEqual(full_basis.states[3].alias('; '), '0; 0; Mode 0, n = 1; Mode 1, n = 1') 

        # Test subspace creation:
        atom_basis = full_basis.atomic_basis 
        motional_basis = full_basis.motional_basis


    def test_z_pauli_basis_vectors(self):
        """Test the vectors of the Z Pauli basis."""
        basis_z = ZPauliBasis([self.spin_a])
        expected_vectors = [
            np.array([1., 0.]),
            np.array([0., 1.])
        ]
        actual_vectors = basis_z.vectors
        for expected, actual in zip(expected_vectors, actual_vectors):
            with self.subTest(expected=expected, actual=actual):
                assert_array_close(expected, actual)

    def test_x_pauli_basis_vectors(self):
        """Test the vectors of the X Pauli basis."""
        basis_x = XPauliBasis([self.spin_a])
        expected_vectors = [
            np.array([0.70710678, 0.70710678]),
            np.array([0.70710678, -0.70710678])
        ]
        actual_vectors = basis_x.vectors
        for expected, actual in zip(expected_vectors, actual_vectors):
            with self.subTest(expected=expected, actual=actual):
                assert_array_close(expected, actual)

    def test_xx_pauli_basis_vectors(self):
        """Test the vectors of the XX Pauli basis."""
        basis_xx = XPauliBasis([self.spin_a, self.spin_b])
        expected_vectors = [
            np.array([0.5, 0.5, 0.5, 0.5]),
            np.array([0.5, -0.5, 0.5, -0.5]),
            np.array([0.5, 0.5, -0.5, -0.5]),
            np.array([0.5, -0.5, -0.5, 0.5])
        ]
        actual_vectors = basis_xx.vectors
        for expected, actual in zip(expected_vectors, actual_vectors):
            with self.subTest(expected=expected, actual=actual):
                assert_array_close(expected, actual)

    def test_subspace_bases(self):
        """ Test projection from 3-level ions to 2-level ions via 2 methods """ 
        full_basis = StandardBasis([self.spin_c, self.spin_d])

        # Test projection by specifying levels to project out. 
        undesired_levels = [self.spin_c.energy_levels[2], self.spin_d.energy_levels[2]] # P1/2 level to project out        
        reduced_basis = full_basis.build_subspace_basis_from_levels_to_project(undesired_levels)

        # Test projection by specifying states          
        states_to_project = []
        for s in full_basis.states:
            for l in undesired_levels:
                if l in s.components:
                    states_to_project.append(s)

        reduced_basis_v2 = full_basis.build_subspace_basis_from_states_to_project(states_to_project)
        for state1, state2 in zip(reduced_basis.states, reduced_basis_v2.states):
            self.assertAlmostEqual(state1.energy, state2.energy, places=10) 
            self.assertEqual(state1.name, state2.name)

    def test_1Q_pauli_product_basis(self):
        """ Test pauli product basis methods """ 
        Pauli_1Q_basis = PauliProductBasis([self.spin_a]) 

        actual_vectors = Pauli_1Q_basis.vectors
        expected_vectors = [
            np.array([1.0, 0.0, 0.0, 1.0]),
            np.array([0.0, 1.0, 1.0, 0.0]),
            np.array([0.0, 1j, -1j, 0.0]),
            np.array([1.0, 0.0, 0.0, -1.0])
        ]
        normalization = 1./np.sqrt((2**1))
        for v in expected_vectors:
            v *= normalization

        labels = Pauli.vector_as_string
        vecs_as_dict = dict(zip(labels, expected_vectors))

        # Test labels 
        for l1, l2 in zip(labels, Pauli_1Q_basis.vector_labels):
            self.assertEqual(l1, l2)

        for expected, actual in zip(expected_vectors, actual_vectors):
            with self.subTest(expected=expected, actual=actual):
                assert_array_close(expected, actual)

        assert_array_close(vecs_as_dict['X'], Pauli_1Q_basis.vector_from_label('X'))

    def test_2Q_pauli_product_basis(self):
        """ Test pauli product basis methods """ 
        Pauli_2Q_basis = PauliProductBasis([self.spin_a, self.spin_b]) 
        actual_vectors = Pauli_2Q_basis.vectors_with_labels

        # Get reference 1-qubit operators, which are used to build N-qubit operators  
        pauli_1Q = dict(zip(Pauli.vector_as_string, Pauli.vector)) 
        
        # Test a set of pauli operators
        labels = ['II', 'YZ', 'YX', 'ZI', 'XX']
        encodings = [
            np.array([0, 0, 0, 0]),
            np.array([1, 0, 1, 1]),
            np.array([1, 1, 1, 0]),
            np.array([0, 0, 1, 0]),
            np.array([1, 1, 0, 0]),
        ]
        expected_encodings = dict(zip(labels, encodings))

        normalization = 1./np.sqrt((2**2))

        for l in labels:
            q1 = l[0]
            q2 = l[1]
            expected = np.kron(pauli_1Q[q1], pauli_1Q[q2])
            # Column-wise flattening 
            expected = (expected.T).flatten() * normalization
            assert_array_close(expected, actual_vectors[l])

            # Test symplectic representation 
            sympl = Pauli_2Q_basis.pauli_to_symplectic(l) 
            assert_array_close(sympl, expected_encodings[l]) 

class TestEnlarge(unittest.TestCase):
    """Embedding operators and superoperators on a subset of degrees of freedom into the full basis."""

    def setUp(self):
        self.rng = np.random.default_rng(1234)
        # Mixed local dimensions (2, 3, 3, 2) so that ordering mistakes cannot cancel by symmetry
        qubit = AtomicStructure.from_species(species='171Yb+', term_symbols=['S1/2'], level_names=['S1/2,0,0', 'S1/2,1,0'])
        qutrit = AtomicStructure.from_species(species='171Yb+', term_symbols=['S1/2', 'P1/2'], level_names=['S1/2,0,0', 'S1/2,1,0', 'P1/2,1,0'])
        self.dofs = [qubit, qutrit, MotionalMode.from_frequency(frequency=3e6*2*np.pi, fock_dimension=3),
                     MotionalMode.from_frequency(frequency=4e6*2*np.pi, fock_dimension=2)]
        self.basis = StandardBasis(self.dofs)
        # Single dof, adjacent, non-adjacent and reversed, three dofs, all dofs permuted
        self.cases = [[self.dofs[i] for i in indices] for indices in [(2,), (1, 2), (3, 1), (2, 0, 3), (3, 2, 1, 0)]]

    def _random_matrix(self, dim):
        return self.rng.normal(size=(dim, dim)) + 1j*self.rng.normal(size=(dim, dim))

    @staticmethod
    def _dim(dofs):
        return int(np.prod([len(dof.energy_levels) for dof in dofs]))

    def _reference_enlarge(self, matrix, dofs):
        """Independent reference: expand `matrix` in matrix units and enlarge each factor with enlarge_one_dof_matrix."""
        dims = [len(dof.energy_levels) for dof in dofs]
        result = np.zeros((self._dim(self.dofs),) * 2, dtype=complex)
        for row, row_multi in enumerate(np.ndindex(*dims)):
            for col, col_multi in enumerate(np.ndindex(*dims)):
                term = np.eye(len(result), dtype=complex)
                for dof, dim, i, j in zip(dofs, dims, row_multi, col_multi):
                    unit = np.zeros((dim, dim))
                    unit[i, j] = 1.
                    term = term @ self.basis.enlarge_one_dof_matrix(unit, dof)
                result += matrix[row, col] * term
        return result

    def test_enlarge_matrix(self):
        for dofs in self.cases:
            with self.subTest(dofs=[self.dofs.index(dof) for dof in dofs]):
                matrix = self._random_matrix(self._dim(dofs))
                assert_array_close(self.basis.enlarge_matrix(matrix, dofs), self._reference_enlarge(matrix, dofs))

    def test_enlarge_superoperator(self):
        """An embedded random channel, applied with the basis's supervector convention, equals sum_k K rho K^† on the full system."""
        for dofs in self.cases:
            with self.subTest(dofs=[self.dofs.index(dof) for dof in dofs]):
                dim, n_kraus = self._dim(dofs), 3
                isometry, _ = np.linalg.qr(self.rng.normal(size=(n_kraus*dim, dim)) + 1j*self.rng.normal(size=(n_kraus*dim, dim)))
                kraus = [isometry[k*dim:(k+1)*dim] for k in range(n_kraus)]  # sum_k K^† K = I
                superoperator = sum(np.kron(k.conj(), k) for k in kraus)

                a = self._random_matrix(self._dim(self.dofs))
                rho = a @ a.conj().T / np.trace(a @ a.conj().T)
                full_kraus = [self._reference_enlarge(k, dofs) for k in kraus]
                expected = sum(k @ rho @ k.conj().T for k in full_kraus)

                full_superoperator = self.basis.enlarge_superoperator(superoperator, dofs)
                actual = self.basis.compute_density_matrix_from_supervector(
                    full_superoperator @ self.basis.compute_supervector_from_density_matrix(rho))
                assert_array_close(actual, expected)

    def test_sparse_input(self):
        dofs = [self.dofs[3], self.dofs[1]]
        for enlarge, dim in [(self.basis.enlarge_matrix, 6), (self.basis.enlarge_superoperator, 36)]:
            with self.subTest(enlarge.__name__):
                matrix = self._random_matrix(dim)
                matrix[np.abs(matrix) < 1.] = 0.
                sparse_result = enlarge(csr_matrix(matrix), dofs)
                self.assertTrue(issparse(sparse_result))
                assert_array_close(sparse_result.toarray(), enlarge(matrix, dofs))

    def test_function_variants(self):
        """The *_function variants match the direct methods for each set of arguments."""
        dofs = [self.dofs[3], self.dofs[1]]
        for enlarge_function, enlarge, dim in [(self.basis.enlarge_matrix_function, self.basis.enlarge_matrix, 6),
                                               (self.basis.enlarge_superoperator_function, self.basis.enlarge_superoperator, 36)]:
            with self.subTest(enlarge.__name__):
                a, b = self._random_matrix(dim), self._random_matrix(dim)
                def matrix_function(t):
                    return np.cos(t) * a + np.sin(t) * b
                enlarged = enlarge_function(matrix_function, dofs)
                self.assertEqual(enlarged.__name__, 'matrix_function')
                for t in (0., 0.7):
                    assert_array_close(enlarged(t=t), enlarge(matrix_function(t), dofs))

    def test_full_basis_in_order_is_unchanged(self):
        basis = StandardBasis(self.dofs[:2])
        matrix, superoperator = self._random_matrix(6), self._random_matrix(36)
        function = lambda: matrix
        self.assertIs(basis.enlarge_matrix(matrix, self.dofs[:2]), matrix)
        self.assertIs(basis.enlarge_superoperator(superoperator, self.dofs[:2]), superoperator)
        self.assertIs(basis.enlarge_matrix_function(function, self.dofs[:2]), function)
        self.assertIs(basis.enlarge_superoperator_function(function, self.dofs[:2]), function)

    def test_errors(self):
        outsider = AtomicStructure.from_species(species='171Yb+', term_symbols=['S1/2'], level_names=['S1/2,0,0', 'S1/2,1,0'])
        one_dof_basis = StandardBasis([self.dofs[0]])
        dof_cases = [
            ('dof not in basis', self.basis, [self.dofs[0], outsider]),
            # Previously returned unchanged, e.g. passing the original dof to a basis with projected-out levels
            ('as many dofs as the basis, none in it', one_dof_basis, [outsider]),
            ('duplicate dofs', self.basis, [self.dofs[0], self.dofs[0]]),
            ('no dofs', self.basis, []),
        ]
        for label, basis, dofs in dof_cases:
            for enlarge in (basis.enlarge_matrix, basis.enlarge_superoperator):
                with self.subTest(label, method=enlarge.__name__):
                    with self.assertRaises(IonSimError):
                        enlarge(np.eye(2), dofs)
        with self.subTest('wrong shape'):
            with self.assertRaises(IonSimError):
                self.basis.enlarge_matrix(np.eye(5), self.dofs[:2])
            with self.assertRaises(IonSimError):  # Hilbert-space matrix passed as a superoperator
                self.basis.enlarge_superoperator(np.eye(6), self.dofs[:2])


if __name__ == '__main__':
    unittest.main()
