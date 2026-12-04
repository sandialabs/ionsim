import unittest

import numpy as np

from ionsim.process import Gate, Circuit
from ionsim.named_operators import Unitary
from ionsim.circuit_builder import CircuitBuilder
from ionsim.degree_of_freedom import AtomicStructure
from ionsim.basis import StandardBasis
from ionsim.ionsim_error import IonSimError


class TestCircuitBuilder(unittest.TestCase):

    def setUp(self):
        self.spin_a = AtomicStructure.from_species(species='171Yb+', term_symbols=['S1/2'], level_names=['S1/2,0,0', 'S1/2,1,0'])
        self.spin_b = AtomicStructure.from_species(species='171Yb+', term_symbols=['S1/2'], level_names=['S1/2,0,0', 'S1/2,1,0'])
        self.dofs = [self.spin_a, self.spin_b]
        self.basis = StandardBasis(self.dofs)

    def test_gates(self):
        """Test the gates produced by the circuit builder match their Unitaries."""

        params = {'phi': 0, 'theta': np.pi/2}

        cases = [
            ('I', [0], {}, Gate.from_unitary(self.basis, Unitary.I, [self.dofs[0]])),
            ('X', [0], {}, Gate.from_unitary(self.basis, Unitary.X, [self.dofs[0]])),
            ('sqrtX', [0], {}, Gate.from_unitary(self.basis, Unitary.sqrtX, [self.dofs[0]])),
            ('Y', [0], {}, Gate.from_unitary(self.basis, Unitary.Y, [self.dofs[0]])),
            ('Z', [0], {}, Gate.from_unitary(self.basis, Unitary.Z, [self.dofs[0]])),
            ('H', [0], {}, Gate.from_unitary(self.basis, Unitary.H, [self.dofs[0]])),
            ('R', [0], params, Gate.from_unitary_function(self.basis, Unitary.R, params, [self.dofs[0]])),
            ('CNOT', [0, 1], {}, Gate.from_unitary(self.basis, Unitary.CNOT, [self.dofs[0], self.dofs[1]])),
            ('CZ', [0, 1], {}, Gate.from_unitary(self.basis, Unitary.CZ, [self.dofs[0], self.dofs[1]])),
            ('MS', [0, 1], params, Gate.from_unitary_function(self.basis, Unitary.MS, params, [self.dofs[0], self.dofs[1]])),
        ]

        for name, qubits, params, exp_gate in cases:
            with self.subTest(gate=name):
                builder = CircuitBuilder()
                builder.set_basis(self.basis)
                getattr(builder, name)(qubits, **params)
                circuit = builder.build()
                act_gate = circuit.gates[0]
                np.testing.assert_almost_equal(exp_gate.process_matrix, act_gate.process_matrix)

    def test_two_qubit_gates_in_larger_register(self):
        """Two-qubit gates on non-adjacent qubits of a 3-qubit register, in reversed order."""
        spins = [AtomicStructure.from_species(species='171Yb+', term_symbols=['S1/2'], level_names=['S1/2,0,0', 'S1/2,1,0'])
                 for _ in range(3)]
        basis = StandardBasis(spins)
        params = {'phi': 0.3, 'theta': np.pi/2}
        cases = [
            ('MS', params, Gate.from_unitary_function(basis, Unitary.MS, params, [spins[2], spins[0]])),
            ('CNOT', {}, Gate.from_unitary(basis, Unitary.CNOT, [spins[2], spins[0]])),
        ]
        for name, gate_params, exp_gate in cases:
            with self.subTest(gate=name):
                builder = CircuitBuilder()
                builder.set_basis(basis)
                getattr(builder, name)([2, 0], **gate_params)
                np.testing.assert_almost_equal(builder.build().gates[0].process_matrix, exp_gate.process_matrix)

    def test_unknown_gate(self):
        """Test the error message thrown when an unknown gate is used."""
        gate_name = 'bad_unimplemented_gate'

        builder = CircuitBuilder()
        builder.set_basis(self.basis)
        builder.gate(gate_name, [0])
        with self.assertRaises(IonSimError) as err:
            builder.build()
        self.assertIn(gate_name, str(err.exception))

    def test_custom_gate(self):
        """Test adding a new gate to the builder."""

        unitary = 2**-0.5 * np.array([[1, 1], [1, 1]])

        def custom_gate(qubits, params, basis, noise, context):
            dofs = [basis.degrees_of_freedom[i] for i in qubits]
            return Gate.from_unitary(basis, unitary, dofs)

        builder = CircuitBuilder()
        builder.set_basis(self.basis)
        builder.set_gate_function('CustomGate', custom_gate)
        builder.gate('CustomGate', [1])
        circuit = builder.build()

        exp_gate = Gate.from_unitary(self.basis, unitary, [self.basis.degrees_of_freedom[1]])
        act_gate = circuit.gates[0]

        np.testing.assert_almost_equal(exp_gate.process_matrix, act_gate.process_matrix)

    def test_gate_alias_keyword_params(self):
        """Test a gate that is an alias to a built-in gate."""

        builder = CircuitBuilder()
        builder.set_basis(self.basis)
        builder.set_alias(to_name='R', from_name='CustomGate',
                          parameter_map={'alpha': 'theta', 'beta': 'phi'})
        builder.gate('CustomGate', [1], alpha=np.pi/2, beta=0)
        circuit = builder.build()

        exp_gate = Gate.from_unitary_function(
            self.basis, Unitary.R, {'theta': np.pi/2, 'phi': 0},
            [self.basis.degrees_of_freedom[1]])
        act_gate = circuit.gates[0]

        np.testing.assert_almost_equal(exp_gate.process_matrix, act_gate.process_matrix)


if __name__ == '__main__':
    unittest.main()
