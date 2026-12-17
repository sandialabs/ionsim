#***************************************************************************************************
# Copyright 2026 National Technology & Engineering Solutions of Sandia, LLC (NTESS).
# Under the terms of Contract DE-NA0003525 with NTESS, the U.S. Government retains certain rights
# in this software.
# Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except
# in compliance with the License. You may obtain a copy of the License at
# http://www.apache.org/licenses/LICENSE-2.0 or in the LICENSE.md file in the root IonSim directory.
#***************************************************************************************************

import numpy as np
from dataclasses import dataclass, field
from abc import ABC
import scipy 
from scipy.integrate import quad_vec
import typing
from typing import Callable, Dict, List, Sequence, get_type_hints, get_origin, get_args
import inspect 
import functools
from functools import reduce, wraps 
from collections import OrderedDict
import itertools
from icecream import ic
from scipy.integrate import quad_vec

from ionsim.custom_math import finite_difference_derivatives
from ionsim.custom_types import Vector, Matrix, as_dense_matrix
from ionsim.energy_level import EnergyLevel, EnergyEigenstate
from ionsim.noise import Noise
from ionsim.basis import DegreeOfFreedom, Basis, StandardBasis, PauliProductBasis
from ionsim.ionsim_error import IonSimError
from ionsim.hamiltonian import Hamiltonian
from ionsim.lindbladian import Lindbladian 
from ionsim.state import State
from ionsim.operators import Operator
from ionsim.ionsim_error import IonSimError
from ionsim import config
from ionsim.config import NUMERICAL_EQUIVALENCE_THRESHOLD



@dataclass(frozen=True, eq=False)
class Process(ABC): 
    """A quantum process represented in a basis of states."""
    basis: Basis
    process_matrix: Matrix
        
    def compute_process_fidelity(self, target_process_matrix: Matrix):
        """Compute the process fidelity with respect to a target process matrix T: Re Tr(T^dagger S)/d^2"""
        return np.vdot(target_process_matrix, self.process_matrix).real/len(self.process_matrix)

    def compute_basis_state_probabilities(self, initial_state: State | None = None) -> Vector: 
        """ Probabilities of finding the system in each state self.basis after applying the process to initial_state. 
            Uses a default initial register state of all atoms in the |0> state if initial_state = None.

            result[j] is the probability of basis.states[j] after the circuit acting on initial_state. 
        """ 
        if not isinstance(self.basis, StandardBasis):
            raise IonSimError(f'Basis-state probabilities need a process in a StandardBasis, not a {type(self.basis).__name__}.')
        if initial_state is None:
            initial_state = State.from_coefficients(self.basis, np.eye(len(self.basis.vectors))[0])
        elif initial_state.basis is not self.basis:
            raise IonSimError('The initial state must be in the same basis as the process.')
        final_state = initial_state.propagate_using_process_matrix(self.process_matrix)
        return np.real(np.diag(final_state.density_matrix))

    def compute_qubit_outcome_probabilities(self, initial_state: State | None = None) -> Vector: 
        """ Probabilities of each computational-basis outcome of a register of qubits after applying the process.
            Every degree of freedom of the (StandardBasis) basis must have two energy levels.  """ 
        if not self.basis.is_qubit_basis:
          raise IonSimError(f'Basis must be a qubit basis.') 
        return self.compute_basis_state_probabilities(initial_state)

@dataclass(frozen=True, eq=False)
class Gate(Process):
    """A quantum gate represented in a basis of states."""
    process_matrix_function: Callable | None = None
    parameters: dict[str, float] = field(default_factory=dict) 

    unitary: Matrix | None = None

    def __post_init__(self):
        # Check that process_matrix_function(**parameter_args) == process_matrix
        if self.process_matrix_function:
            if not (self.process_matrix_function(**self.parameters) == self.process_matrix).all():
                raise IonSimError(f"Error, process matrix function and process matrix attributes do not correspond.")


    @classmethod #TODO: let default target_dofs be all degrees of freedom
    def from_unitary(cls, basis: Basis, unitary: Matrix, target_dofs: list[DegreeOfFreedom]):
        """Build a gate from a unitary-gate matrix."""
        full_unitary = basis.enlarge_matrix(unitary, target_dofs)
        process_matrix = basis.compute_superoperator_from_unitary_operator(full_unitary)
        return cls(basis, process_matrix, unitary=full_unitary)

    @classmethod
    def from_unitary_function(cls, basis: Basis, unitary_function: Callable,
            parameters: dict[str, float], target_dofs: list[DegreeOfFreedom], noise: Noise | None = None):
        """Build a gate from a unitary-gate function and its arguments."""
        parameter_names = list(parameters.keys())
        full_function = basis.enlarge_matrix_function(unitary_function, target_dofs)
        process_matrix_function = basis.create_superoperator_function_from_unitary_operator_function(full_function)
        if noise is not None:
            process_matrix_function = noise.add_noise_to_matrix_function(process_matrix_function)
        return cls(basis, process_matrix_function(**parameters), process_matrix_function, parameters)

    @classmethod
    def from_process_matrix_function(cls, basis: Basis, process_matrix_function: Callable,
            parameters: dict[str, float], noise: Noise | None = None):
        """Build a gate from a process-matrix function and its arguments."""
        if noise is None or noise.parameter_name not in parameters:
            return cls(basis, process_matrix_function(**parameters), process_matrix_function, parameters)
        process_matrix_function = noise.add_noise_to_matrix_function(process_matrix_function)
        return cls(basis, process_matrix_function(**parameters), process_matrix_function, parameters)

    @classmethod
    def from_hamiltonian_function(cls, basis: StandardBasis, hamiltonian_function: Callable, duration: float,  
            parameters: dict[str, float], target_dofs: list[DegreeOfFreedom], noise: Noise | None = None):
        """ Build a gate from a function that returns a Hamiltonian object and its arguments."""
        parameter_names = list(parameters.keys())

        @wraps(hamiltonian_function)
        def process_matrix_function(*args, **kwargs):
            gate = cls.from_hamiltonian(basis, hamiltonian_function(*args, **kwargs), duration)
            return gate.process_matrix

        if noise is not None and noise.parameter_name in parameter_names:
            process_matrix_function = noise.add_noise_to_matrix_function(process_matrix_function)

        return cls(basis, process_matrix_function(**parameters), process_matrix_function, parameters)

    @classmethod
    def from_hamiltonian(cls, basis: StandardBasis, hamiltonian: Hamiltonian, duration: float,
            dofs_to_trace_out: list[DegreeOfFreedom] | None = None,
            initial_wavefunctions_for_dofs_to_trace_out: list[Vector] | None = None,
            reduced_basis: StandardBasis | None=None, 
            states_to_project: list[EnergyEigenstate] | None=None,
            levels_to_project: list[EnergyLevel] | None=None,
            ode_solver: str = 'odeintz',
            *,
            initial_density_matrices_for_dofs_to_trace_out: list[Matrix] | None = None,
            **ode_solver_kwargs):
        """ Build a gate by solving the Schrodinger equation for a complete set of initial states.

            - optional argument to trace out DOF or project out states. 
            - for tracing out, give either initial wavefunctions or (keyword-only) initial density matrices of the DOFs to trace out. 
                A density matrix is replaced by the ensemble of its eigenvectors, weighted by its eigenvalues.
            - for projection info, specify a dictionary with keys 'basis' : StandardBasis & 'states to project' : list[EnergyEigenstate]
            - The gate is built in the reduced or projected basis. 
            - For a gate on a reduced Hilbert space, we use the convention that first DOFS (e.g. motional) are traced out and then 
                a further projection may occur. Therefore, the projection information should be included on the reduced Hilbert space 
                after tracing out DOFs.  
            - The gate is built from the unitary exp(-i H t) when Hamiltonian.is_time_independent holds and the basis has at most
                config.MAX_STATES_FOR_DEFAULT_HAMILTONIAN_EXPONENTIAL states, and by solving the Schrodinger equation otherwise.
        """ 
        if dofs_to_trace_out is not None:
            if initial_wavefunctions_for_dofs_to_trace_out is not None and initial_density_matrices_for_dofs_to_trace_out is not None:
                raise IonSimError('Give either initial wavefunctions or initial density matrices for the degrees of freedom to trace out, not both.')
            if initial_wavefunctions_for_dofs_to_trace_out is not None:
                _check_dofs_to_trace_out(basis, dofs_to_trace_out, initial_wavefunctions_for_dofs_to_trace_out)
                ensembles = [[(1., wavefunction)] for wavefunction in initial_wavefunctions_for_dofs_to_trace_out]
            else:
                _check_dofs_to_trace_out(basis, dofs_to_trace_out, initial_density_matrices_for_dofs_to_trace_out)
                ensembles = []
                for density_matrix in initial_density_matrices_for_dofs_to_trace_out:
                    weights, vectors = np.linalg.eigh(density_matrix)
                    ensembles.append([(weight, vector) for weight, vector in zip(weights, vectors.T) if abs(weight) > NUMERICAL_EQUIVALENCE_THRESHOLD])
        projection, reduced_basis, states_to_project, unwanted_state_indices, computational_indices = _determine_projection_components(reduced_basis, states_to_project, levels_to_project, basis, dofs_to_trace_out)

        # For a time-independent Hamiltonian, the full-space unitary propagator is a matrix exponential, computed once and applied to each
        # initial state. The matrix exponential needs a dense matrix, and a sparse Hamiltonian gives a sparse one.
        propagator = None
        if hamiltonian.is_time_independent and len(basis.states) <= config.MAX_STATES_FOR_DEFAULT_HAMILTONIAN_EXPONENTIAL:
            propagator = scipy.linalg.expm(-1j * as_dense_matrix(hamiltonian.get_matrix(0), warn=False) * duration)

        def final_wavefunctions(initial_wavefunctions_by_dof: dict[DegreeOfFreedom, Vector] | None=None):
            """ The final wavefunctions of the basis states, or of the reduced basis states tensored with the initial wavefunctions of
                the traced-out DoFs: the columns of the (possibly projected) unitary U, or of the map V = U(. tensor psi). """
            # When tracing out DoFs, the gate acts on the reduced basis.
            initial_vectors = basis.vectors if dofs_to_trace_out is None else reduced_basis.vectors
            wavefunctions = []
            for i, vector in enumerate(initial_vectors):
                if states_to_project and (i in unwanted_state_indices):
                    # Skip basis states that we will ultimately project out.
                    continue

                if dofs_to_trace_out is None:
                    initial_state = State.from_wavefunction(basis, vector)
                else:
                    initial_state = State.from_wavefunction_with_new_components(basis, vector, initial_wavefunctions_by_dof)

                if propagator is not None:
                    final_state = initial_state.propagate_using_unitary(propagator)
                else:
                    final_state = initial_state.propagate_using_schrodinger_equation(hamiltonian, duration, ode_solver=ode_solver, **ode_solver_kwargs)
                    if 'time_evals' in ode_solver_kwargs:
                        final_state = final_state[-1]
                # At the end of each evolution, project out the unwanted states.
                # It is equivalent to do the projection at this stage (before building the process matrix)
                #  compared to projecting the full process matrix.
                if projection:
                    final_state = final_state.project_out_states(states_to_project, reduced_basis)
                wavefunctions.append(final_state.wavefunction)
            return np.array(wavefunctions).T

        # TODO: how can we do multiprocessing outside of main?
        # from concurrent.futures import ProcessPoolExecutor
        # def propagate(vector):
        #     if traced_out_dofs is None:
        #         initial_state = State.from_wavefunction(basis, vector)
        #     else:
        #         # wavefunction = basis.build_wavefunction(vector, traced_out_initial_wavefunction, [traced_out_dof])
        #         # TODO: crate the method above and use instead of line below
        #         wavefunction = np.kron(vector, traced_out_initial_wavefunction)
        #         initial_state = State.from_wavefunction(basis, wavefunction)
        #     initial_state.propagate_using_schrodinger_equation(hamiltonian, duration)
        # with ProcessPoolExecutor() as executor:
        #     results = executor.map(propagate, reduced_basis.vectors)
        # final_states = list(results)
        if dofs_to_trace_out is None:
            # Directly compute the superoperator conj(U) \otimes U
            unitary = final_wavefunctions()
            return cls(reduced_basis, reduced_basis.compute_superoperator_from_unitary_operator(unitary), unitary=unitary)

        # The gate is linear in the initial state, so it is the weighted sum over all products of one member of the ensemble per
        # traced-out DoF. For each product, the process matrix is the sum of conj(K) x K over the Kraus operators K = e^dagger V,
        # one for each basis state e of the traced-out DoFs.
        process_matrix = 0
        for product in itertools.product(*ensembles):
            weights, wavefunctions = zip(*product)
            V = final_wavefunctions(dict(zip(dofs_to_trace_out, wavefunctions, strict=True)))  # DoFs hash by identity
            process_matrix = process_matrix + np.prod(weights) * sum(reduced_basis.compute_superoperator_from_unitary_operator(kraus_operator)
                                                                     for kraus_operator in _kraus_operators(basis, V, dofs_to_trace_out))
        return cls(reduced_basis, process_matrix, unitary=None)

    @classmethod
    def from_lindbladian(cls, basis: StandardBasis, lindbladian: Lindbladian, duration: float, 
            dofs_to_trace_out: list[DegreeOfFreedom] | None = None,
            initial_density_matrices_for_dofs_to_trace_out: list[Matrix] | None = None,
            reduced_basis: StandardBasis | None=None, 
            states_to_project: list[EnergyEigenstate] | None=None,
            levels_to_project: list[EnergyLevel] | None=None,
            lindbladian_commutes_at_later_times: bool = False, 
            ode_solver: str = 'odeintz',
            lindbladian_time_independent: bool | None = None,
            **ode_solver_kwargs):
        """ Build a gate using either the matrix-exponentiated Lindbladian or by solving the Lindblad master equation for a complete set of initial states.
        
            - optional argument to trace out DOF or project out states. 
            - for projecting, specify a dictionary with keys 'basis' : StandardBasis & 'states to project' : list[EnergyEigenstate]
            - for tracing out, give one initial density matrix per DOF to trace out.
            - The gate is built in the reduced or projected basis. 
            - The gate is built from exp(L t) when Lindbladian.is_time_independent holds, no DOF is traced out, and the basis has at most
                config.MAX_STATES_FOR_DEFAULT_LINDBLADIAN_EXPONENTIAL states, and by solving the master equation otherwise.
            - lindbladian_commutes_at_later_times=True builds the gate from exp(integral of L(t) dt). It is never the default, since the
                commutation is not checked.
            - lindbladian_time_independent: None (default) decides by Lindbladian.is_time_independent and the size cap above.
                True builds the gate from exp(L(0) duration) whatever the basis size (as the GST gate models expect; not checked,
                and not combined with tracing out, which raises). False never uses the matrix exponential.
        """
        # TODO: Include tracing out DOF functionality 
        if dofs_to_trace_out is not None:
            _check_dofs_to_trace_out(basis, dofs_to_trace_out, initial_density_matrices_for_dofs_to_trace_out)
            # Pair each traced-out DoF with its initial density matrix (DoFs hash by identity).
            initial_density_matrices_by_dof = dict(zip(dofs_to_trace_out, initial_density_matrices_for_dofs_to_trace_out))

        projection, reduced_basis, states_to_project, unwanted_state_indices, computational_indices = _determine_projection_components(reduced_basis, states_to_project, levels_to_project, basis, dofs_to_trace_out)

        # For a time-independent Lindbladian, the full-space propagator is a matrix exponential, computed once and applied
        # to each initial state. When tracing out, the default is d(d+1)/2 solves on the reduced space, which is cheaper
        # than the exponential of the N^2 x N^2 Lindbladian.
        # The matrix exponential and quad_vec need dense matrices, and a sparse Lindbladian gives sparse ones.
        if lindbladian_time_independent is None:
            use_exponential = (dofs_to_trace_out is None and lindbladian.is_time_independent
                               and len(basis.states) <= config.MAX_STATES_FOR_DEFAULT_LINDBLADIAN_EXPONENTIAL)
        elif lindbladian_time_independent:
            if dofs_to_trace_out is not None:
                raise IonSimError("lindbladian_time_independent=True cannot be combined with dofs_to_trace_out; leave it None to "
                                  "trace out by solving the master equation.")
            use_exponential = True
        else:
            use_exponential = False
        if use_exponential:
            propagator = scipy.linalg.expm(as_dense_matrix(lindbladian.get_matrix(0), warn=False) * duration)
        elif lindbladian_commutes_at_later_times:
            L_integral, err = quad_vec(lambda t: as_dense_matrix(lindbladian.get_matrix(t), warn=False), 0., duration)
            propagator = scipy.linalg.expm(L_integral)
        else:
            propagator = None

        # Without tracing out, a matrix-exponentiated propagator is the projection of the process matrix onto the computational states.
        # Building it column by column would cost N^2 matrix-vector products of size N^2.
        if propagator is not None and dofs_to_trace_out is None:
            process_matrix = basis.project_superoperator(propagator, computational_indices) if projection else propagator
            return cls(reduced_basis, process_matrix, unitary=None)

        # Column i*d + j of the process matrix is the gate applied to |j><i|, for all i,j in the d-dimensional Hilbert space. When tracing
        # out DoFs, the gate acts on the reduced basis: we propagate each |j><i| on the reduced basis tensored with the fixed initial
        # density matrices for the traced-out DoFs.
        initial_vectors = basis.vectors if dofs_to_trace_out is None else reduced_basis.vectors

        def final_density_matrix(i: int, j: int) -> Matrix:
            """ The gate applied to |j><i|: adjoin the initial density matrices of the traced-out DoFs, evolve, project, and trace out. """
            # Necessary to do |vector_p > <vector| to get correct basis ordering after projection
            initial_density_matrix = np.outer(initial_vectors[j], initial_vectors[i])
            if dofs_to_trace_out is None:
                initial_state = State.from_density_matrix(basis, initial_density_matrix)
            else:
                initial_state = State.from_density_matrix_with_new_components(basis, initial_density_matrix, initial_density_matrices_by_dof)
            if propagator is not None:
                final_state = initial_state.propagate_using_process_matrix(propagator)
            else:
                final_state = initial_state.propagate_using_master_equation(lindbladian, duration, ode_solver=ode_solver, **ode_solver_kwargs)
                if 'time_evals' in ode_solver_kwargs:
                    final_state = final_state[-1]
            if projection:
                final_state = final_state.project_out_states(states_to_project, reduced_basis)
            if dofs_to_trace_out is not None:
                # The partial trace is linear, so applying it to the evolved (generally non-Hermitian) operator |j><i| x rho_traced
                # gives the action of the reduced channel on |j><i|.
                final_state = final_state.trace_out_degrees_of_freedom(dofs_to_trace_out)
            return final_state.density_matrix

        # When projecting, skip the basis states that will be projected out: their columns are zero, and skipping their evolution
        # saves substantially on computation.
        kept_indices = [i for i in range(len(initial_vectors)) if i not in unwanted_state_indices]
        # The evolution, the projection and the partial trace commute with the adjoint for any H, and the traced-out density matrices
        # are Hermitian (checked above). So the gate on |j><i| with j < i is the adjoint of the gate on |i><j|: d(d+1)/2 evolutions
        # instead of d^2.
        final_density_matrices = {}
        for i in kept_indices:
            for j in kept_indices:
                final_density_matrices[i, j] = final_density_matrices[j, i].conj().T if j < i else final_density_matrix(i, j)
        process_matrix = np.array([reduced_basis.compute_supervector_from_density_matrix(final_density_matrices[i, j])
                                   for i in kept_indices for j in kept_indices]).T # tranpose ensures column behavior
        return cls(reduced_basis, process_matrix, unitary=None)

    @classmethod
    def from_lindbladian_function(cls, basis: StandardBasis, lindbladian_function: Callable, duration: float,  
            parameters: dict[str, float], noise: Noise | None = None, lindbladian_commutes_at_later_times: bool = False,
            lindbladian_time_independent: bool | None = None):
        """ Build a gate from a lindbladian function and its arguments."""
        parameter_names = list(parameters.keys())

        @wraps(lindbladian_function)
        def process_matrix_function(*args, **kwargs):
            gate = cls.from_lindbladian(basis, lindbladian_function(*args, **kwargs), duration,
                                        lindbladian_commutes_at_later_times=lindbladian_commutes_at_later_times,
                                        lindbladian_time_independent=lindbladian_time_independent)
            return gate.process_matrix

        if noise is not None and noise.parameter_name in parameter_names:
            process_matrix_function = noise.add_noise_to_matrix_function(process_matrix_function)

        return cls(basis, process_matrix_function(**parameters), process_matrix_function, parameters)

    def compute_pauli_error_rates(self) -> dict[str, float]:
        """ Computes Pauli channel error rates via the Pauli twirled approximation,
            returned in a dictionary with entries (channel name, error rate) """ 
        if self.basis.is_qubit_basis:
            pauli_group_basis = PauliProductBasis(self.basis.degrees_of_freedom)
            pauli_transfer_matrix = pauli_group_basis.superoperator_to_pauli_transfer_matrix(self.process_matrix, self.basis)
        else:
            raise IonSimError(f"Pauli channel error rates require a basis of qubits only.")

        # Extract error channel rate from Pauli transfer matrix (PTM) for each pauli group operator. 
        # Walsh-Hadamard transform relates eigenvalues of PTM to to error rates in Pauli channel representation. 
        error_rates = pauli_group_basis.walsh_hadamard_transformation_matrix @ np.diag(pauli_transfer_matrix)
        return dict(zip(pauli_group_basis.vector_labels, error_rates)) 
 
    def convert_to_pauli_basis(self):
        """ Converts a Gate object to the Pauli Product basis. Returns a Gate object """ 
        if isinstance(self.basis, PauliProductBasis):
            return self

        if self.basis.is_qubit_basis:
            qubits = self.basis.degrees_of_freedom 
            pauli_basis = PauliProductBasis(qubits) 
        else:
            raise IonSimError(f"Creating a Gate in the Pauli basis requires a basis of qubits only.")

        if self.process_matrix_function:
            @wraps(self.process_matrix_function)
            def ptm_function(*args, **kwargs):
                return pauli_basis.superoperator_to_pauli_transfer_matrix(self.process_matrix_function(*args, **kwargs), self.basis)
            return Gate.from_process_matrix_function(basis = pauli_basis, process_matrix_function = ptm_function, parameters = self.parameters) 
        else:
            pauli_transfer_matrix = pauli_basis.superoperator_to_pauli_transfer_matrix(self.process_matrix, self.basis)
            return Gate(basis = pauli_basis, process_matrix = pauli_transfer_matrix) 

# @dataclass(frozen=True, eq=False)
# class PauliGate(Gate):
#     """A quantum gate in the z-Pauli spin basis.""" # TODO: Should we say "qubit basis" instead?

#     # TODO: check if basis is a z-Pauli spin basis.
#     # TODO: does this class require a StandardBasis input?

#     @staticmethod
#     def get_unitary(name: str):
#         """Get a unitary-gate matrix from its name."""
#         return _UNITARY_GATES[name]

#     @classmethod
#     def from_named_unitary(cls, basis: Basis, name: str, *args, **kwargs):
#         """Build a gate from the name of a unitary gate."""
#         unitary = cls.get_unitary(name)
#         return cls.from_unitary(basis, unitary, *args, **kwargs)

#     @staticmethod
#     def get_unitary_function(name: str):
#         """Get a unitary-gate function from its name."""
#         return _UNITARY_GATE_FUNCTIONS[name]

#     @classmethod
#     def from_named_unitary_function(cls, basis: Basis, name: str, *args, **kwargs):
#         """Build a gate from the name of a unitary-gate function."""
#         unitary_function = cls.get_unitary_function(name)
#         return cls.from_unitary_function(basis, unitary_function, *args, **kwargs)


@dataclass(frozen=True, eq=False)
class Circuit(Process):
    """A quantum circuit (i.e., a series of gates) in a basis of states."""
    gates: list[Gate]

    @classmethod
    def from_gates(cls, gates: list[Gate], noise: Noise | None = None):
        """Build a circuit from a series of gates in the same basis."""
        if any(gate.basis is not gates[0].basis for gate in gates):
            raise IonSimError('All gates in a circuit must be in the same basis.')

        if len(gates) == 0:
            raise IonSimError(f"List of gates must not be empty, received: {gates}.")

        deterministic = (noise is None) or all([noise.parameter_name not in gate.parameters for gate in gates])
        if deterministic: 
            process_matrix = _combine_process_matrices([gate.process_matrix for gate in gates])
            return cls(gates[0].basis, process_matrix, gates)

        # The noise is quasi-static and shared by the whole circuit: for each noise value, every gate with the noisy
        # parameter is evaluated at its base value plus that same offset, the gates are composed, and the circuit is
        # averaged over the noise. 
        assert noise is not None  # the deterministic case above covers noise=None
        bindings: list[tuple[Callable, inspect.BoundArguments, float] | None] = []
        for gate in gates:
            if gate.process_matrix_function is not None and noise.parameter_name in gate.parameters:
                bound = inspect.signature(gate.process_matrix_function).bind(**gate.parameters)
                bound.apply_defaults()
                bindings.append((gate.process_matrix_function, bound, bound.arguments[noise.parameter_name]))
            else:
                bindings.append(None)

        def circuit_process_matrix(delta: float) -> Matrix:
            """The circuit's process matrix with the noisy parameter of each noisy gate offset by delta."""
            process_matrix: Matrix | None = None
            for gate, binding in zip(gates, bindings):
                if binding is None:
                    gate_process_matrix = gate.process_matrix
                else:
                    process_matrix_function, bound, base_value = binding
                    bound.arguments[noise.parameter_name] = base_value + delta
                    gate_process_matrix = process_matrix_function(*bound.args, **bound.kwargs)
                # Gates are in chronological order, so later gates act on the left
                process_matrix = gate_process_matrix if process_matrix is None else gate_process_matrix @ process_matrix
            assert process_matrix is not None  # gates is not empty
            return process_matrix

        process_matrix = noise.average_function(circuit_process_matrix)
        assert isinstance(process_matrix, np.ndarray)  # averaging matrices gives a matrix
        return cls(gates[0].basis, process_matrix, gates)

    def predict_outcome_probability(self, initial_state: State, outcome_operator: Operator) -> float:
        """ Computes a probability of observing an outcome when applying the circuit to a state. 
            
            Outcome is specified as a POVM projector operator, e.g. |0><0| 
        
        """ 
        return predict_outcome_probability_from_process_matrix(initial_state, self.process_matrix, outcome_operator)

    def predict_outcome_probabilities(self, initial_state: State, outcome_operators: list[Operator]) -> list[float]:
        """ Computes a list of probabilities of observing outcomes when applying the circuit to a state. 
            
            Outcomes are specified as a list of projector operators, e.g. [|0><0|, |1><1|]. 
        
        """ 
        outcome_probabilities = []
        # It is more efficient to evaluate the circuit's action on the state ONCE and then loop over outcome operators. 

        # Propagate the init state using the circuit 
        propagated_state = initial_state.propagate_using_process_matrix(self.process_matrix) 

        # Represent state and outcome operators in superket/superbra form 
        for outcome_op in outcome_operators:
            outcome_probabilities.append((outcome_op.superbra @ propagated_state.supervector).real) 

        return np.array(outcome_probabilities)

def _combine_process_matrices(process_matrices: list[Matrix]):
    """Combine a series of process matrices (in chronological order) into a single process matrix for the whole circuit."""
    if len(process_matrices) == 1:
        return process_matrices[0]
    else:
        return np.linalg.multi_dot(process_matrices[::-1])


def predict_outcome_probability_from_process_matrix(initial_state: State, process_matrix: Matrix, outcome_operator: Operator) -> float:
    """ Predicts the outcome of a process matrix on a state after measurement/projection <==> outcome operator """   
    propagated_state = initial_state.propagate_using_process_matrix(process_matrix)
    return (outcome_operator.superbra @ propagated_state.supervector).real  

def predict_outcome_probabilities_from_process_matrix(initial_state: State, process_matrix: Matrix, outcome_matrix: Matrix) -> Vector:
    """ Predicts the probabilities of outcomes of a process matrix on a state after measurement/projection <==> outcome operator """   
    propagated_state = initial_state.propagate_using_process_matrix(process_matrix)
    return (outcome_matrix @ propagated_state.supervector).real  


def _parse_projection_input(reduced_basis: StandardBasis | None=None, states_to_project: list[EnergyEigenstate] | None=None, 
                            levels_to_project: list[EnergyLevel] | None = None, full_basis: StandardBasis | None=None) -> tuple:
    """ Function to parse user input for projection information. """
    # Parse for states or levels to project 
    if not states_to_project: 
        if not levels_to_project: 
            raise IonSimError("Projection dictionary must include levels or states to project out. Received keys: {projection_input.keys()}") 

        # Extract states to project from levels, each state once even if it contains several of the levels
        if full_basis is None:
            raise IonSimError(f"Specify full Hilbert space basis if providing levels instead of states to project out.")
        states_to_project = [s for s in full_basis.states if any(l in s.components for l in levels_to_project)]

    # Build basis or retrieve 
    if reduced_basis is None:
        # Build reduced basis from full basis + projection states 
        if full_basis is None:
            raise IonSimError(f"Specify full Hilbert space basis if not providing reduced basis.")
        reduced_basis = full_basis.build_subspace_basis_from_states_to_project(states_to_project)

    # A StandardBasis is a product of levels, so removing an arbitrary set of states can leave a subspace it cannot represent. The
    # reduced basis must have one state per remaining state; otherwise the process matrix would not match the basis it is stored in.
    if full_basis is not None:
        remaining_states = len(full_basis.states) - len(states_to_project)
        if len(reduced_basis.states) != remaining_states:
            raise IonSimError(f"Projecting out {len(states_to_project)} states leaves {remaining_states} states, but the reduced basis has "
                              f"{len(reduced_basis.states)}. A StandardBasis is a product of levels, so the states to project out must "
                              f"correspond to whole levels of the degrees of freedom. Use levels_to_project to project out such levels.")
    return (reduced_basis, states_to_project)

def _check_dofs_to_trace_out(basis: StandardBasis, dofs_to_trace_out: list[DegreeOfFreedom], initial_states: list | None):
    """ Raise an error unless one initial state is given for each DoF to trace out, each of these DoFs is in the basis once, and
        each initial state has the dimension of its DoF, with each initial density matrix Hermitian. """
    if not initial_states:
        raise IonSimError('Initial states must be given for the degrees of freedom to trace out.')
    if len(dofs_to_trace_out) != len(initial_states):
        raise IonSimError(f'Received {len(initial_states)} initial states for {len(dofs_to_trace_out)} degrees of freedom to trace out.')

    basis_dofs = set(basis.degrees_of_freedom)
    seen = set()
    for dof in dofs_to_trace_out:
        if dof not in basis_dofs:
            raise IonSimError(f'Degree of freedom to trace out {dof} is not in the basis.')
        if dof in seen:
            raise IonSimError(f'Degree of freedom to trace out {dof} was specified more than once.')
        seen.add(dof)

    for dof, initial_state in zip(dofs_to_trace_out, initial_states):
        dimension = len(dof.energy_levels)
        if np.shape(initial_state) not in [(dimension,), (dimension, dimension)]:
            raise IonSimError(f'Initial state of the degree of freedom to trace out {dof} has shape {np.shape(initial_state)}, but the '
                              f'degree of freedom has dimension {dimension}.')
        if np.ndim(initial_state) == 2 and not np.allclose(initial_state, np.conj(initial_state).T, rtol=0, atol=NUMERICAL_EQUIVALENCE_THRESHOLD):
            raise IonSimError(f'Initial density matrix of the degree of freedom to trace out {dof} is not Hermitian.')

def _kraus_operators(basis: StandardBasis, V: Matrix, dofs_to_trace_out: list[DegreeOfFreedom]):
    """ The Kraus operators e^dagger V of a map V into the basis, one for each basis state e of the DoFs to trace out."""
    dims = [len(dof.energy_levels) for dof in basis.degrees_of_freedom]
    traced = [i for i, dof in enumerate(basis.degrees_of_freedom) if any(dof is other for other in dofs_to_trace_out)]
    tensor = np.moveaxis(V.reshape(*dims, V.shape[1]), traced, range(len(traced)))
    return tensor.reshape(int(np.prod([dims[i] for i in traced])), -1, V.shape[1])

def _determine_projection_components(reduced_basis: StandardBasis | None=None, states_to_project: list[EnergyEigenstate] | None=None, 
                                    levels_to_project: list[EnergyLevel] | None=None, basis: StandardBasis | None=None, dofs_to_trace_out: list[DegreeOfFreedom] | None = None):
    """ Organizes the projection input arguments/components. Calls a parsing function to ensure all the necessary information is included."""
    projection = reduced_basis or states_to_project or levels_to_project
    if projection:
        reduced_basis, states_to_project = _parse_projection_input(reduced_basis, states_to_project, levels_to_project, basis)
        unwanted_state_indices = {basis.states.index(state) for state in states_to_project}
        computational_indices = [i for i in range(len(basis.states)) if i not in unwanted_state_indices] 
        if dofs_to_trace_out is not None:
            raise NotImplementedError("Tracing out DOFs & projecting out states is not yet supported in this function.")
    else:
        unwanted_state_indices = set()
        computational_indices = []
        if dofs_to_trace_out is None:
            reduced_basis = basis
        else:
            reduced_basis = StandardBasis([dof for dof in basis.degrees_of_freedom if dof not in dofs_to_trace_out])

    return projection, reduced_basis, states_to_project, unwanted_state_indices, computational_indices

def _constant_process_matrix_function(process_matrix: Matrix, index: int) -> Callable:
    """ A function with no arguments returning a fixed gate's process matrix (for circuit process matrix functions) """
    def constant_process_matrix():
        return process_matrix
    constant_process_matrix.__name__ = f"fixed_gate_{index}"
    return constant_process_matrix


@dataclass(frozen=True, eq=False)
class Circuit(Process):
    """A quantum circuit (i.e., a series of gates) in a basis of states."""
    gates: list[Gate]
    process_matrix_function: Callable | None = None
    #parameters: None | dict[str, float] = field(default_factory=dict) 

 #    def __post_init__(self):
 #        # Check that process_matrix_function(*parameter_args) == process_matrix 
 #        parameter_names, arguments = list(self.parameters.keys()), list(self.parameters.values())
 #        if self.process_matrix_function:
 #            if not (self.process_matrix_function(*arguments) == self.process_matrix).all:
 #                raise IonSimError(f"Error, process matrix function and process matrix attributes do not correspond.")

    @classmethod
    def from_gates(cls, gates: list[Gate], noise: Noise | None = None, gate_labels: list[str] | None = None,
                    parameter_names: dict[str, str] | None = None):
        """ Build a circuit from a series of gates in the same basis.

            gate_labels / parameter_names: optional namespacing labels (one per gate) and shared parameter names for the
            circuit's process matrix function; see Circuit_Process_Matrix_Function.

            noise: optional circuit-level quasistatic noise. The same displacement of noise.parameter_name is applied to every
            gate with a parameter of that name, and the circuit is averaged over the noise distribution. The circuit's process
            matrix function takes the distribution's parameters as arguments (e.g. 'theta_noise_standard_deviation').
        """
        #TODO: Gates are matched by parameter name, so a parameter name with different meanings in different gates would
        # all be displaced; targeting specific gates (e.g. by gate label) would remove this ambiguity.
        if any(gate.basis is not gates[0].basis for gate in gates):
            raise IonSimError('All gates in a circuit must be in the same basis.')

        if len(gates) == 0:
            raise IonSimError(f"List of gates must not be empty, received: {gates}.")

        deterministic = (noise is None) or all([noise.parameter_name not in gate.parameters for gate in gates])

        # Circuit process matrix function: gates with a process matrix function contribute their parameters; fixed gates
        # (no function, e.g. Gate.from_unitary) enter as constants. Circuit-level noise is averaged inside the function.
        gate_functions = []
        constant_functions = {}
        for k, gate in enumerate(gates):
            if gate.process_matrix_function is not None:
                gate_functions.append(gate.process_matrix_function)
            else:
                gate_functions.append(constant_functions.setdefault(id(gate), _constant_process_matrix_function(gate.process_matrix, k)))

        # Reverse gate function order by convention (last gate in original list is first gate to apply)
        gate_functions = gate_functions[::-1]
        labels = None if gate_labels is None else list(gate_labels)[::-1]
        circuit_process_matrix_function = Circuit_Process_Matrix_Function(gate_functions, noise = None if deterministic else noise,
                                                gate_labels = labels, parameter_names = parameter_names)

        if deterministic:
            process_matrix = _combine_process_matrices([gate.process_matrix for gate in gates])
        else:
            # Circuit-level noise: the same displacement of the noisy parameter in every gate that takes it (each gate at its own
            # parameter values), averaged over the noise distribution.
            def displaced_circuit(darg):
                matrices = []
                for gate in gates:
                    # TODO: Consider providing a list of gates that take in the quasistatic noise and add a check so that a same-name parameter in a non-quasitatic noise gate doesn't get used.  
                    if gate.process_matrix_function is not None and noise.parameter_name in gate.parameters:
                        # by keyword, so the gate's parameter order need not match its function's signature
                        arguments = dict(gate.parameters)
                        arguments[noise.parameter_name] = arguments[noise.parameter_name] + darg
                        matrices.append(gate.process_matrix_function(**arguments))
                    else:
                        matrices.append(gate.process_matrix)
                return _combine_process_matrices(matrices)
            process_matrix = noise.average(displaced_circuit)
        return cls(gates[0].basis, process_matrix, gates, circuit_process_matrix_function)

    def predict_outcome_probability(self, initial_state: State, outcome_operator: Operator) -> float:
        """ Computes a probability of observing an outcome when applying the circuit to a state. 
            
            Outcome is specified as a POVM projector operator, e.g. |0><0| 
        
        """ 
        return predict_outcome_probability_from_process_matrix(initial_state, self.process_matrix, outcome_operator)

    def predict_outcome_probabilities(self, initial_state: State, outcome_operators: list[Operator]) -> list[float]:
        """ Computes a list of probabilities of observing outcomes when applying the circuit to a state. 
            
            Outcomes are specified as a list of projector operators, e.g. [|0><0|, |1><1|]. 
        
        """ 
        outcome_probabilities = []
        # It is more efficient to evaluate the circuit's action on the state ONCE and then loop over outcome operators. 

        # Propagate the init state using the circuit 
        propagated_state = initial_state.propagate_using_process_matrix(self.process_matrix) 

        # Represent state and outcome operators in superket/superbra form 
        for outcome_op in outcome_operators:
            outcome_probabilities.append((outcome_op.superbra @ propagated_state.supervector).real) 

        return np.array(outcome_probabilities)

    def build_outcome_probability_function(self, initial_state: State, outcome_operator: Operator) -> Callable:
        """ Returns a function that returns an outcome probability as a function of circuit model parameters """  
        def outcome_probability_function(**kwargs):
            return predict_outcome_probability_from_process_matrix(initial_state, self.process_matrix_function(**kwargs), outcome_operator) 

        if hasattr(self.process_matrix_function, '__signature__'):
            outcome_probability_function.__signature__ = self.process_matrix_function.__signature__

        outcome_probability_function.__name__ = "outcome_probability" 
        outcome_probability_function.__doc__ = "Outcome probability given a circuit acted on an initial state.\n"
        outcome_probability_function.process_matrix_function = self.process_matrix_function 
        return outcome_probability_function

    def build_outcome_probabilities_function(self, initial_state: State, outcome_operators: list[Operator]) -> Callable:
        """ Returns a function that returns a vector of outcome probabilities as a function of circuit model parameters """  
        if self.process_matrix_function is None:
            return [None for _ in range(len(outcome_operators))] 

        outcome_matrix = np.vstack([outcome_op.superbra for outcome_op in outcome_operators])
        def outcome_probabilities_function(**kwargs):
            return predict_outcome_probabilities_from_process_matrix(initial_state, self.process_matrix_function(**kwargs), outcome_matrix)

        if hasattr(self.process_matrix_function, '__signature__'):
            outcome_probabilities_function.__signature__ = self.process_matrix_function.__signature__
        outcome_probabilities_function.__name__ = "outcome_probabilities" 
        outcome_probabilities_function.__doc__ = "Outcome probabilities given a circuit acted on an initial state.\n"
        outcome_probabilities_function.process_matrix_function = self.process_matrix_function 
        return outcome_probabilities_function


## Process matrix and outcome probability helper functions         
def _combine_process_matrices(process_matrices: list[Matrix]):
    """Combine a series of process matrices (in chronological order) into a single process matrix for the whole circuit."""
    if len(process_matrices) == 1:
        return process_matrices[0]
    else:
        return reduce(lambda later, earlier: later @ earlier, process_matrices[::-1])  # faster than np.linalg.muli_dot when you have long circuits 
        #return np.linalg.multi_dot(process_matrices[::-1])

def predict_outcome_probability_from_process_matrix(initial_state: State, process_matrix: Matrix, outcome_operator: Operator) -> float:
    """ Predicts the outcome of a process matrix on a state after measurement/projection <==> outcome operator """   
    propagated_state = initial_state.propagate_using_process_matrix(process_matrix)
    return (outcome_operator.superbra @ propagated_state.supervector).real  

def predict_outcome_probabilities_from_process_matrix(initial_state: State, process_matrix: Matrix, outcome_matrix: Matrix) -> Vector:
    """ Predicts the probabilities of outcomes of a process matrix on a state after measurement/projection <==> outcome operator """   
    propagated_state = initial_state.propagate_using_process_matrix(process_matrix)
    return (outcome_matrix @ propagated_state.supervector).real  


class GateProcessMatrixCache:
    """ Least-recently-used cache of gate process matrices, keyed by gate function and argument values.

        One cache can be shared by several circuit process matrix functions (e.g. every circuit of a GST design) so that a
        gate evaluated at the same arguments is computed once across all circuits.
    """
    def __init__(self, max_size: int = 2048):
        self.max_size = int(max_size)
        self._entries = OrderedDict()
        self.hits = 0
        self.misses = 0

    @staticmethod
    def _key_part(value):
        """ Hashable representation of an argument value, or None if it cannot be cached """
        if isinstance(value, np.ndarray):
            return ('ndarray', value.shape, value.dtype.str, value.tobytes())
        if isinstance(value, (bool, int, float, complex, np.number)):
            return value
        try:
            hash(value)
            return value
        except TypeError:
            return None

    def evaluate(self, function: Callable, arguments: dict) -> Matrix:
        """ function(**arguments), from the cache when possible """
        if self.max_size <= 0:
            return function(**arguments)
        key_parts = tuple((name, self._key_part(value)) for name, value in arguments.items())
        if any(part is None for _, part in key_parts):
            return function(**arguments)
        key = (function, key_parts)
        if key in self._entries:
            self._entries.move_to_end(key)
            self.hits += 1
            return self._entries[key]
        self.misses += 1
        matrix = function(**arguments)
        self._entries[key] = matrix
        while len(self._entries) > self.max_size:
            self._entries.popitem(last=False)
        return matrix

    def clear(self):
        self._entries.clear()
        self.hits = 0
        self.misses = 0

    def __len__(self):
        return len(self._entries)


class Circuit_Process_Matrix_Function():
    """ Builds a single process matrix function for a circuit, represented as a composition of gates
            where each gate is represented by its own gate process matrix function.

        - This class builds a single callable that returns the process matrix for the circuit.

        - The class organizes and tracks each gate model input arguments in order to avoid namespace
            conflicts: the argument 'theta' of gate function 'R' becomes 'R__theta'. With gate_labels, arguments are
            namespaced by gate label instead, e.g. 'Gxpi2:0.theta' for separator '.'.

        - Shared parameters: parameter_names maps namespaced arguments to circuit parameter names. Arguments mapped to the
            same name share one value (and derivatives with respect to it include every argument it feeds).

        - Functions that are repeated are computed once per call and reused. Gate process matrices are also cached
            across calls by their argument values, so perturbing one parameter (e.g. for finite differences) only
            re-evaluates the gate functions that depend on it.

        - Circuit-level (quasistatic) noise: when a Noise object is given, the process matrix is averaged over the noisy
            parameter, with the same displacement applied to every gate that takes that parameter (i.e. the noise is
            constant within the circuit and varies circuit-to-circuit). Gate-level noise is handled by the gate functions.
            The noise distribution's parameters are also arguments of the circuit function, named
            '<noisy parameter>_noise_<pdf parameter>' (e.g. 'theta_noise_standard_deviation') with defaults equal to the
            Noise's values, so derivatives with respect to them give sensitivities to the noise distribution.

        - Derivatives of functions of the circuit process matrix (e.g. outcome probabilities) with respect to gate
            parameters are computed by finite differences; see gradient(), jacobian(), hessian(), derivatives().
    """

    def __init__(self, gate_models: Sequence[Callable], separator: str = "__", noise: Noise | None = None,
                    cache_size: int = 2048, evaluator_tolerance: float | None = None, gate_labels: Sequence[str] | None = None,
                    parameter_names: dict[str, str] | None = None, gate_cache: GateProcessMatrixCache | None = None,
                    noisy_gate_labels: Sequence[str] | None = None):
        """
            gate_models: a sequence to represent the order of gates applied in the circuit

            separator: a string used for namespacing parameters within a gate model, e.g. "X_pi2__thetaX"
                refers to the parameter arg thetaX within the gate model function X_pi2.

            noise: optional circuit-level quasistatic Noise; see class docstring.

            noisy_gate_labels: optional labels of the gates whose noise.parameter_name argument the circuit-level noise
                displaces (default: every gate with an argument of that name).

            cache_size: maximum number of gate process matrices cached across calls (0 disables caching, e.g. for
                gate functions that are not deterministic). Ignored if gate_cache is given.

            evaluator_tolerance: relative accuracy of the gate functions, used to size finite-difference steps.
                Defaults to machine precision (appropriate for matrix exponentials); use the ODE solver tolerance for
                solver-based gates.

            gate_labels: optional label for each gate (parallel to gate_models). Arguments are then namespaced by label rather
                than by function name, so the same function used for two labels has independent parameters, and differently
                built functions sharing a __name__ are allowed. Gates with the same label must use the same function.

            parameter_names: optional {namespaced argument: circuit parameter name}. Arguments mapped to the same name are
                shared. Unmapped arguments keep their namespaced names.

            gate_cache: optional GateProcessMatrixCache shared with other circuit functions.
        """
        self.separator = separator
        self.gate_sequence = list(gate_models)
        self.noise = noise
        self.evaluator_tolerance = evaluator_tolerance
        self.gate_cache = gate_cache if gate_cache is not None else GateProcessMatrixCache(cache_size)

        if gate_labels is None:
            self.gate_labels = [f.__name__ for f in self.gate_sequence]
            labels_given = False
        else:
            self.gate_labels = [str(label) for label in gate_labels]
            labels_given = True
            if len(self.gate_labels) != len(self.gate_sequence):
                raise ValueError(f"gate_labels must have one label per gate; received {len(self.gate_labels)} labels for {len(self.gate_sequence)} gates.")

        # Unique gate units (label -> function), in first-appearance order
        self._unit_functions: dict[str, Callable] = {}
        for label, function in zip(self.gate_labels, self.gate_sequence):
            if label in self._unit_functions and self._unit_functions[label] is not function:
                if labels_given:
                    raise ValueError(f"Gate label {label!r} is used with two different functions.")
                raise ValueError(f"Duplicate function name '{label}' -- two distinct functions can't share a name. Rename one or pass gate_labels.")
            self._unit_functions[label] = function
        self.unique_functions = list({id(f): f for f in self.gate_sequence}.values())

        self._param_map: dict[str, tuple] = {} # namespaced name -> (gate label, original name)
        self._type_hints: dict[str, type] = {}
        # Circuit parameters for the noise distribution: circuit parameter name -> pdf parameter name
        self._noise_parameters: dict[str, str] = {}
        self._build_signature(parameter_names)

        # Namespaced arguments displaced by circuit-level noise
        self._noisy_arguments = []
        if self.noise is not None:
            noisy_labels = None if noisy_gate_labels is None else {str(label) for label in noisy_gate_labels}
            self._noisy_arguments = [namespace for namespace, (label, orig_name) in self._param_map.items()
                                     if orig_name == self.noise.parameter_name and (noisy_labels is None or label in noisy_labels)]

    # Cache controls (kept on the helper for convenience)
    @property
    def cache_size(self) -> int:
        return self.gate_cache.max_size

    @cache_size.setter
    def cache_size(self, value: int):
        self.gate_cache.max_size = int(value)

    @property
    def cache_hits(self) -> int:
        return self.gate_cache.hits

    @property
    def cache_misses(self) -> int:
        return self.gate_cache.misses

    @property
    def parameter_names(self) -> list[str]:
        """ Names of the circuit function's parameters (keyword arguments), in order """
        return list(self._parameters.keys())

    def _build_signature(self, parameter_names: dict[str, str] | None = None):
        """ Builds the circuit parameters: namespaced gate arguments, optionally renamed / shared via parameter_names """
        parameter_names = dict(parameter_names or {})
        self._parameters: dict[str, list[str]] = OrderedDict()   # circuit parameter name -> namespaced arguments it feeds
        self._defaults: dict[str, object] = {}
        for label, f in self._unit_functions.items():
            sig = inspect.signature(f)
            try:
                hints = get_type_hints(f)
            except Exception:
                hints = {} # skip if this fails

            for name, param in sig.parameters.items():
                if param.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD):
                    raise NotImplementedError(f"{label} uses *args/**kwargs, not supported.")
                namespace = f"{label}{self.separator}{name}"
                if namespace in self._param_map:
                    raise ValueError(f"Parameter collision in '{namespace}'")
                self._param_map[namespace] = (label, name)
                if name in hints:
                    self._type_hints[namespace] = hints[name]
                circuit_name = parameter_names.pop(namespace, namespace)
                self._parameters.setdefault(circuit_name, []).append(namespace)
                if param.default is not inspect.Parameter.empty and circuit_name not in self._defaults:
                    self._defaults[circuit_name] = param.default

        # Noise distribution parameters (circuit-level noise acting on at least one gate argument)
        noise_acts = self.noise is not None and any(orig == self.noise.parameter_name for _, orig in self._param_map.values())
        if noise_acts:
            for pdf_parameter, value in self.noise.pdf_parameters.items():
                if self.noise.parameterized_pdf is None:
                    break
                default_name = self.noise.argument_name(pdf_parameter)
                circuit_name = parameter_names.pop(default_name, default_name)
                if circuit_name in self._parameters:
                    raise ValueError(f"Noise parameter name {circuit_name!r} collides with a gate parameter; rename it with parameter_names.")
                self._parameters[circuit_name] = []
                self._defaults[circuit_name] = value
                self._noise_parameters[circuit_name] = pdf_parameter

        if parameter_names:
            raise ValueError(f"parameter_names refers to unknown argument(s) {sorted(parameter_names)}. Arguments are: {sorted(self._param_map)}.")

        # An inspect.Signature is only possible when every parameter name is a Python identifier (not e.g. 'Gxpi2:0.theta')
        if all(name.isidentifier() for name in self._parameters):
            params = [inspect.Parameter(name, inspect.Parameter.KEYWORD_ONLY,
                                        default=self._defaults.get(name, inspect.Parameter.empty)) for name in self._parameters]
            self.__signature__ = inspect.Signature(params)

    @staticmethod
    def _type_matches(value, expected) -> bool:
        """ Check 'value' at runtime against a type hint (expected) """
        if expected is typing.Any or expected is inspect.Parameter.empty:
            return True

        if expected in (int, float, complex) and (isinstance(value, (int, float, complex)) or hasattr(value, "dtype")):
            return True

        origin = get_origin(expected)
        if origin is typing.Union:
            return any(Circuit_Process_Matrix_Function._type_matches(value, arg) for arg in get_args(expected))

        if origin is not None:
            try:
                return isinstance(value, origin)
            except TypeError:
                return True

        if isinstance(expected, type):
            if expected is float and isinstance(value, int):
                return True
            try:
                return isinstance(value, expected)
            except TypeError:
                return True

        return True # unrecognized hint, don't fail in this case

    def check_types(self, **kwargs) -> list[str]:
        """ Returns human readable messages for type-hint vs. actual type mismatch """

        errors = []
        for name, value in kwargs.items():
            for namespace in self._parameters.get(name, []):
                expected = self._type_hints.get(namespace)
                if expected is None:
                    continue
                if not self._type_matches(value, expected):
                    fname, orig_name = self._param_map[namespace]
                    expected_repr = getattr(expected, "__name__", str(expected))
                    errors.append(f"{name} (={value!r}) expected {expected_repr} for {fname}'s '{orig_name}', got {type(value).__name__}")
        return errors

    def missing_required(self, **kwargs) -> list[str]:
        """ Returns names of required parameters not supplied"""
        return [name for name in self._parameters if name not in self._defaults and name not in kwargs]

    def _bind_arguments(self, kwargs: dict) -> dict:
        """ Validates keyword arguments and returns the value of every namespaced gate argument (defaults applied,
            shared parameters fanned out to each argument they feed) """
        missing = self.missing_required(**kwargs)
        if missing:
            raise TypeError(f"Missing required argument(s): {missing}")

        unexpected = set(kwargs) - set(self._parameters)
        if unexpected:
            raise TypeError(f"Unexpected argument(s): {sorted(unexpected)}. Valid arguments are: {self.parameter_names}")

        errors_type = self.check_types(**kwargs)
        if errors_type:
            raise TypeError("Type mismatch: " + "; ".join(errors_type))

        arguments = {}
        for name, namespaces in self._parameters.items():
            value = kwargs[name] if name in kwargs else self._defaults[name]
            for namespace in namespaces:
                arguments[namespace] = value
        return arguments

    def _evaluate_gate(self, label: str, arguments: dict) -> Matrix:
        """ Evaluate one gate (by label), using the process matrix cache when possible """
        return self.gate_cache.evaluate(self._unit_functions[label], arguments)

    def clear_cache(self):
        """ Empty the gate process matrix cache """
        self.gate_cache.clear()

    def _compose(self, arguments: dict) -> Matrix:
        """ Circuit process matrix for the values of every namespaced gate argument (no circuit-level noise) """
        per_unit_kwargs = {label: {} for label in self._unit_functions}
        for namespace, value in arguments.items():
            label, orig_name = self._param_map[namespace]
            per_unit_kwargs[label][orig_name] = value

        # evaluate each unique gate once and reuse the result at every instance of that gate
        results = {label: self._evaluate_gate(label, per_unit_kwargs[label]) for label in self._unit_functions}
        matrices = [results[label] for label in self.gate_labels]
        return reduce(lambda g1,g2: g1 @ g2, matrices)

    def __call__(self, **kwargs):
        """ method for Callable behavior """
        arguments = self._bind_arguments(kwargs)

        if not self._noisy_arguments:
            return self._compose(arguments)

        # Circuit-level quasistatic noise: same displacement for every gate argument named after the noisy parameter, averaged
        # over the noise distribution (with its parameters as given, defaulting to the Noise's values)
        pdf_parameters = {pdf_parameter: kwargs[name] for name, pdf_parameter in self._noise_parameters.items() if name in kwargs}
        def displaced_circuit(darg):
            displaced = dict(arguments)
            for namespace in self._noisy_arguments:
                displaced[namespace] = arguments[namespace] + darg
            return self._compose(displaced)
        return self.noise.average(displaced_circuit, **pdf_parameters)

    def derivatives(self, function: Callable, wrt: list[str], order: int = 2, bounds: dict[str, tuple] | None = None,
                        evaluator_tolerance: float | None = None, relative_step: float | None = None,
                        relative_step_second_order: float | None = None, **kwargs):
        """ Value, first, and (for order = 2) second derivatives of a function of the circuit parameters.

            - function: callable taking the namespaced circuit parameters as keyword arguments, e.g. the output of
                Circuit.build_outcome_probability_function() or build_outcome_probabilities_function().
            - wrt: namespaced parameter names to differentiate with respect to, e.g. ["R__theta", "R__phi"].
            - bounds: optional {parameter name: (lower, upper)}; one-sided differences are used next to a bound, and
                automatically wherever the function is non-finite on one side (e.g. a rate at zero).
            - evaluator_tolerance / relative_step / relative_step_second_order: step-size control, see
                ionsim.custom_math.finite_difference_derivatives. evaluator_tolerance defaults to the helper's setting.
            - kwargs: parameter values where the derivatives are evaluated (all required parameters).

            Returns (value, jacobian, hessian) with jacobian[name] = dValue/dName and hessian[name1][name2]
            = d2Value/dName1 dName2 (each shaped like the function output); hessian is None for order = 1.
        """
        if isinstance(wrt, str):
            raise TypeError(f"wrt must be a list of parameter names; received the string {wrt!r}.")
        wrt = list(wrt)
        unknown = set(wrt) - set(self._parameters)
        if unknown:
            raise ValueError(f"Unknown parameter name(s) in 'wrt': {sorted(unknown)}")
        missing = [name for name in wrt if name not in kwargs]
        if missing:
            raise ValueError(f"Values must be given for every parameter in 'wrt'; missing {missing}.")
        if bounds is not None:
            unknown_bounds = set(bounds) - set(wrt)
            if unknown_bounds:
                raise ValueError(f"Bounds given for parameter(s) not in 'wrt': {sorted(unknown_bounds)}")

        fixed_values = {k: v for k, v in kwargs.items() if k not in wrt}
        x0 = np.array([float(kwargs[name]) for name in wrt])

        def vector_argument_function(x):
            return function(**fixed_values, **dict(zip(wrt, x)))

        if evaluator_tolerance is None:
            evaluator_tolerance = self.evaluator_tolerance
        bound_list = None if bounds is None else [tuple(bounds.get(name, (None, None))) for name in wrt]
        value, jac, hess = finite_difference_derivatives(vector_argument_function, x0, order=order, evaluator_tolerance=evaluator_tolerance,
                                    relative_step=relative_step, relative_step_second_order=relative_step_second_order, bounds=bound_list)

        jacobian = {name: jac[i] for i, name in enumerate(wrt)}
        hessian = None
        if hess is not None:
            hessian = {name_i: {name_j: hess[i, j] for j, name_j in enumerate(wrt)} for i, name_i in enumerate(wrt)}
        return value, jacobian, hessian

    def gradient(self, scalar_function: Callable, wrt: list[str], **kwargs):
        """ Derivatives of a scalar function (e.g. an outcome probability) with respect to (wrt) a list of parameters,
            with all else (kwargs) fixed. kwargs specifies the point where the gradient is evaluated, e.g. "Rx__theta" = value.

            Returns (value, gradients) where gradients is {name: dValue/dName} for every name in 'wrt'.
            Accepts the step-control keyword arguments of derivatives().
        """
        value, gradients, _ = self.derivatives(scalar_function, wrt, order=1, **kwargs)
        return value, gradients

    def jacobian(self, vector_function: Callable, wrt: list[str], **kwargs):
        """ Same as gradient (above) but for a vector-valued output (e.g. multiple outcome probabilities)
            Returns (value, jac) where jac[name] has shape (len(output),)
        """
        value, jac, _ = self.derivatives(vector_function, wrt, order=1, **kwargs)
        return value, jac

    def hessian(self, scalar_function: Callable, wrt: list[str], **kwargs) -> dict:
        """ Second derivatives of a scalar function: returns {name1: {name2: d2Value/dName1 dName2}} """
        _, _, hess = self.derivatives(scalar_function, wrt, order=2, **kwargs)
        return hess

    def hessian_per_outcome(self, vector_function: Callable, wrt: list[str], outcome_labels: list[str] | None = None, **kwargs) -> dict:
        """ Second derivatives of a vector-valued function (e.g. outcome probabilities), per output component.
            Returns {name1: {name2: {outcome label: d2p_label/dName1 dName2}}}; labels default to 0, 1, ...
        """
        _, _, hess = self.derivatives(vector_function, wrt, order=2, **kwargs)
        n_outcomes = hess[wrt[0]][wrt[0]].shape[0]
        outcome_labels = list(range(n_outcomes)) if outcome_labels is None else list(outcome_labels)
        if len(outcome_labels) != n_outcomes:
            raise ValueError(f"Outcome labels has {len(outcome_labels)} instead of {n_outcomes}.")
        return {i: {j: {label: hess[i][j][k] for k, label in enumerate(outcome_labels)} for j in wrt} for i in wrt}
