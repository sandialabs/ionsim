#***************************************************************************************************
# Copyright 2026 National Technology & Engineering Solutions of Sandia, LLC (NTESS).
# Under the terms of Contract DE-NA0003525 with NTESS, the U.S. Government retains certain rights
# in this software.
# Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except
# in compliance with the License. You may obtain a copy of the License at
# http://www.apache.org/licenses/LICENSE-2.0 or in the LICENSE.md file in the root IonSim directory.
#***************************************************************************************************

import numpy as np
from numpy.fft import ifft, fft, fft2, fftshift, ifftshift 
from dataclasses import dataclass, replace
from functools import reduce
from icecream import ic

from ionsim.energy_level import EnergyEigenstate
from ionsim.operators import Operator, CouplingOperator
from ionsim.atomic_internal_energy_level import AtomicInternalEnergyLevel
from ionsim.degree_of_freedom import DegreeOfFreedom, AtomicStructure, MotionalMode
from ionsim.custom_types import Vector, Matrix
from ionsim.ionsim_error import IonSimError
from ionsim.hamiltonian import Hamiltonian
from ionsim.lindbladian import Dissipator, Lindbladian
from ionsim.named_operators import Fock, Pauli
from ionsim.collective_motional_energy_level import CollectiveMotionalEnergyLevel 
from ionsim.basis import Basis, StandardBasis

 
@dataclass(frozen=True, eq=False)       
class State:
    """A quantum state in a basis of states."""
    basis: Basis
    density_matrix: Matrix
    wavefunction: Vector | None = None

    @property
    def supervector(self) -> Vector:
        return self.basis.compute_supervector_from_density_matrix(self.density_matrix)

    @property
    def motional_state(self):
        """ Motional portion of the state, if it exists. Returns None if no motional DOFs """ 
        if not self.basis.motional_modes: 
            return None 

        # Trace out atomic structure DOFs to obtain a purely motional state  
        return self.trace_out_degrees_of_freedom(self.basis.atomic_structure_dofs)

    @classmethod
    def from_coefficients(cls, basis: Basis, coefficients: list[float]): 
        """Build a state from a list of basis-state coefficients."""
        wavefunction = basis.compute_wavefunction_from_coefficients(coefficients)
        density_matrix = basis.compute_density_matrix_from_wavefunction(wavefunction)
        return cls(basis, density_matrix, wavefunction)
        
    @classmethod
    def from_wavefunction(cls, basis: Basis, wavefunction: Vector):
        """Build a state from a wavefunction in a particular basis."""
        density_matrix = basis.compute_density_matrix_from_wavefunction(wavefunction)
        return cls(basis, density_matrix, wavefunction)

    @classmethod
    def from_density_matrix(cls, basis: Basis, density_matrix: Matrix):
        """Build a state from a density matrix in a particular basis."""
        return cls(basis, density_matrix)

    @classmethod
    def from_supervector(cls, basis: Basis, supervector: Vector):
        """Build a state from a supervector in a particular basis."""
        density_matrix = basis.compute_density_matrix_from_supervector(supervector)
        return cls(basis, density_matrix)

    @classmethod
    def from_wavefunction_with_new_component(cls, basis: Basis, current_wavefunction: Vector, new_component: Vector, new_dof: DegreeOfFreedom):
        """Build a state from a wavefunction while adding component on a new degree of freedom. See from_wavefunction_with_new_components() docstring """
        return cls.from_wavefunction_with_new_components(basis, current_wavefunction, {new_dof: new_component})

    @classmethod
    def from_wavefunction_with_new_components(cls, basis: Basis, current_wavefunction: Vector, new_components: dict[DegreeOfFreedom, Vector]):
        """ Build a state from a wavefunction while adding components with new degrees of freedom.
            - basis is the full basis, containing both the current and the new degrees of freedom.
            - current_wavefunction is defined on the degrees of freedom of `basis` that are not
              keys of `new_components`, ordered as they appear in `basis`.
            - new_components maps each new DOF to its wavefunction (a vector of length equal to that DOF's
              dimension). The new DOFs may appear at any position in `basis`, and the dict order does not matter.
              DOFs are matched by identity (`is`), consistent with how DOFs are compared elsewhere.
            - The resulting state is the product state of current_wavefunction and the new components.
        """
        # Check that user specified a new DOF
        if len(new_components) == 0:
            raise IonSimError('At least one new degree of freedom must be specified.')

        # Gather DOFs of full basis and look for new DOFS in the basis; record indices in the full basis.
        dofs = list(basis.degrees_of_freedom)
        new_dof_indices = [] # new DOF indices in the full basis, in the iteration order of new_components
        component_vectors = [] # new components, in the same order as new_dof_indices
        for new_dof, component in new_components.items():
            matches = [i for i, dof in enumerate(dofs) if dof is new_dof]
            if not matches:
                raise IonSimError(f'New degree of freedom {new_dof} is not in the basis.')
            new_dof_indices.append(matches[0])
            component_vectors.append(np.asarray(component))
        original_dof_indices = [i for i in range(len(dofs)) if i not in new_dof_indices]

        # Get dimension of each DOF in basis
        dims = [len(dof.energy_levels) for dof in dofs]

        # Check dimensionality of each component matches its corresponding dof
        for index, component in zip(new_dof_indices, component_vectors):
            if component.shape != (dims[index],):
                raise IonSimError(f'New component has shape {component.shape}, but its degree of freedom has dimension {dims[index]}.')

        # Check dimensionality of the current wavefunction matches the remaining dofs
        current_wavefunction = np.asarray(current_wavefunction)
        original_dims = [dims[i] for i in original_dof_indices]
        if current_wavefunction.shape != (int(np.prod(original_dims)),):
            raise IonSimError(
                f'Current wavefunction has shape {current_wavefunction.shape}, but the remaining degrees of '
                f'freedom have total dimension {int(np.prod(original_dims))}.'
            )

        # Build the product state as a tensor with axes ordered (current dofs..., new dofs...),
        # then permute the axes into the basis ordering.
        tensor_prod_state = current_wavefunction.reshape(original_dims)
        for component in component_vectors:
            tensor_prod_state = np.multiply.outer(tensor_prod_state, component)
        
        dof_ordering_in_basis = original_dof_indices + new_dof_indices

        # Flatten with column-wise ordering 
        wavefunction = np.transpose(tensor_prod_state, np.argsort(dof_ordering_in_basis)).reshape(-1)

        density_matrix = basis.compute_density_matrix_from_wavefunction(wavefunction)
        return cls(basis, density_matrix, wavefunction)

    @classmethod
    def from_density_matrix_with_new_components(cls, basis: Basis, current_density_matrix: Matrix, new_components: dict[DegreeOfFreedom, Matrix]):
        """ Build a state from a density matrix while adding density matrices on new degrees of freedom.
            Same conventions as from_wavefunction_with_new_components(). The current density matrix need not be
            Hermitian, e.g. |i><j| when a process matrix is built one column at a time.
        """
        if len(new_components) == 0:
            raise IonSimError('At least one new degree of freedom must be specified.')
        # The Kronecker product orders the DOFs (current dofs..., new dofs...), and enlarge_matrix() permutes them into the basis ordering.
        current_dofs = [dof for dof in basis.degrees_of_freedom if all(dof is not new_dof for new_dof in new_components)]
        product = reduce(np.kron, new_components.values(), np.asarray(current_density_matrix))
        return cls(basis, basis.enlarge_matrix(product, current_dofs + list(new_components)))

    @classmethod
    def from_state(cls, basis: Basis, state: 'State'):
        """Build a state from a state, which could be in a different basis."""
        density_matrix = state.get_density_matrix_in_new_basis(basis)
        if state.wavefunction is not None:
            wavefunction = state.get_wavefunction_in_new_basis(basis)
            return cls(basis, density_matrix, wavefunction)
        return cls(basis, density_matrix)

    def propagate_using_process_matrix(self, process_matrix: Matrix):
        """
            Propagate the state by applying a process matrix to the supervector.
            This builds and returns a new state in the same basis as the initial state.
        """
        supervector = process_matrix.dot(self.supervector)
        density_matrix = self.basis.compute_density_matrix_from_supervector(supervector)
        return State(self.basis, density_matrix)

    def propagate_using_unitary(self, unitary: Matrix):
        """
            Propagate the state by applying a unitary: U psi to the wavefunction, or U rho U^dagger to the density matrix of a state
            without a wavefunction. This builds and returns a new state in the same basis as the initial state.
        """
        if self.wavefunction is None:
            return State.from_density_matrix(self.basis, unitary.dot(self.density_matrix).dot(unitary.conj().T))
        return State.from_wavefunction(self.basis, unitary.dot(self.wavefunction))

    def propagate_using_schrodinger_equation(self, hamiltonian: Hamiltonian, duration: float,
            time_evals: Vector | None = None, **kwargs):
        """
            Propagate the state by solving the time-dependent Schrodinger equation.
            This builds and returns a new state in the same basis as the initial state.
        """
        if self.wavefunction is None:
            raise IonSimError('The state must have a well-defined wavefunction.')
        times, psis = hamiltonian.evolve_wavefunction(self.wavefunction, duration, time_evals, **kwargs)
        if time_evals is None:
            density_matrix = self.basis.compute_density_matrix_from_wavefunction(psis[-1])
            return State(self.basis, density_matrix, psis[-1])
        rhos = [self.basis.compute_density_matrix_from_wavefunction(psi) for psi in psis]
        return [State(self.basis, rho, psi) for rho, psi in zip(rhos, psis)]

    def propagate_using_master_equation(self, lindbladian: Lindbladian, duration: float,
            time_evals: Vector | None = None, **kwargs):
        """
            Propagate the state by solving the time-dependent Lindblad master equation.
            This builds and returns a new state in the same basis as the initial state.
        """

        times, supervectors = lindbladian.evolve_supervector(self.supervector, duration, time_evals, **kwargs)
        if time_evals is None:
            density_matrix = self.basis.compute_density_matrix_from_supervector(supervectors[-1])
            return State(self.basis, density_matrix)
        rhos = [self.basis.compute_density_matrix_from_supervector(psi) for psi in supervectors]
        return [State(self.basis, rho) for rho in rhos]

    def propagate_using_pauli_channel(self, Pauli_error_rates: dict[str, float]):
        """ Propagates a state under the action of a Pauli channel, specified by its error rates 

            Pauli channel acting on a state rho: 
                E[rho] = sum_{a} P_a rho P_a 
                
                - E is the channel
                - P_a is a Pauli operator from the N-qubit Pauli group 
                - rho is the input state's density matrix  
                - E[rho] is the output state's density matrix  
        """
        d2 = len(Pauli_error_rates)
        N_qubits = int(np.log2(d2))//2

        propagated_density_matrix = np.zeros_like(self.density_matrix) 
        assert d2 == propagated_density_matrix.size 
        pauli_operators = Pauli.product_operators(N_qubits)
        for pauli_label in Pauli_error_rates.keys(): 
            propagated_density_matrix += Pauli_error_rates[pauli_label] * (pauli_operators[pauli_label] @ self.density_matrix @ pauli_operators[pauli_label]) 
        return State.from_density_matrix(self.basis, propagated_density_matrix) 
    
    def get_wavefunction_in_new_basis(self, new_basis: Basis):
        """Get the wavefunction in a new basis."""
        if new_basis is self.basis or self.wavefunction is None:
            return self.wavefunction
        return self.basis.change_basis_of_vector(self.wavefunction, new_basis)

    def get_density_matrix_in_new_basis(self, new_basis: Basis):
        """Get the density matrix in a new spin basis."""
        if new_basis is self.basis:
            return self.density_matrix
        return self.basis.change_basis_of_matrix(self.density_matrix, new_basis) 
    
    def compute_state_fidelity(self, target_density_matrix: Matrix):
        """Compute the state fidelity with respect to a target density matrix."""
        return np.trace(np.dot(self.density_matrix, target_density_matrix)).real
    
    def compute_basis_state_probabilities(self):
        """Compute the probability of measuring each basis state."""
        probabilities = [
            np.trace(self.basis.compute_projector_matrix(vector).dot(self.density_matrix)).real
            for vector in self.basis.vectors
        ]
        # There are numerical issues where it's possible to get probabilities like 1.0000..01 and -1e-16
        return np.clip(probabilities, 0., 1.)

    def compute_basis_state_probabilities_from_effect_matrix(self, effect_matrix):
        """ Computes probability of measuring each basis state via a d x d^2 measurement effect matrix """ 
        d = int(np.sqrt(len(self.supervector)))
        if effect_matrix.shape != (d, d**2):
            raise ValueError(f"Effect matrix must have shape {(d, d2)}.")

        probabilities = (effect_matrix @ self.supervector).real
        return np.clip(probabilities, 0., 1.)
 
    def compute_density_matrix_traced_over_degree_of_freedom(self, degree_of_freedom: DegreeOfFreedom):
        """Compute a reduced density matrix by tracing out a degree of freedom in the basis, i.e., by summing over its index
            of the density matrix written as a tensor with one row and one column index per degree of freedom."""
        dofs = self.basis.degrees_of_freedom
        matches = [i for i, dof in enumerate(dofs) if dof is degree_of_freedom]
        if not matches:
            raise IonSimError(f'Degree of freedom to trace out {degree_of_freedom} is not in the basis.')
        if len(matches) > 1:
            raise IonSimError(f'Degree of freedom to trace out {degree_of_freedom} appears {len(matches)} times in the basis.')
        index_of_dof = matches[0]
        dims = [len(dof.energy_levels) for dof in dofs]
        new_size = int(len(self.basis.vectors)/dims[index_of_dof])
        tensor = np.asarray(self.density_matrix).reshape(dims + dims)
        return np.trace(tensor, axis1=index_of_dof, axis2=index_of_dof + len(dims), dtype='complex').reshape(new_size, new_size)

    def project_to_qubit_subspace(self, non_qubit_levels: list[AtomicInternalEnergyLevel]):
        """ Projects the state onto the qubit subspace """
        # Return self if already in qubit subspace
        if self.basis.is_qubit_basis():
            return self
        else:
            return self.project_out_levels(non_qubit_levels)

    def project_out_levels(self, levels: list, new_basis: StandardBasis | None=None):
        """ Project state into a subspace without the requested levels. Returns the projected state """ 
        # Create basis as subspace of the current state's basis  
        if new_basis is None:
            new_basis = build_subspace_basis_from_levels_to_project(levels)

        # Get indices to project out by finding where the levels are in the basis
        projection_indices = [] 
        for i, state in enumerate(self.basis.states):
            project = any([l in state.components for l in levels]) 
            if project:
                projection_indices.append(i)

        projection_indices = set(projection_indices)
        states_to_project = [self.basis.states[i] for i in projection_indices] 
        return self.project_out_states(states_to_project, new_basis) 
                    
    def project_out_states(self, states_to_project_out: list[EnergyEigenstate], new_basis: StandardBasis | None=None):
        """Return a projected state by projecting out a set of levels in the enlarged basis into a new basis."""

        if not isinstance(self.basis, StandardBasis):
            raise IonSimError("Projection of density matrix requires a Standard Basis of EnergyEigenstates.")

        # Get indices corresponding to these states' locations in the enlarged basis
        projection_indices = [self.basis.states.index(state) for state in states_to_project_out] 
        if projection_indices == []:
            return self

        computational_indices = [i for i in range(len(self.basis.states)) if i not in projection_indices] 

        # Compute projected density matrix
        projected_density_matrix = self.density_matrix[np.ix_(computational_indices, computational_indices)] 

        # Check if we need to re-order the basis to match the sorted order in new_basis  
        permutation = np.argsort(computational_indices)
        projected_density_matrix = projected_density_matrix[np.ix_(permutation, permutation)] 

        # Create the new basis from the list of states to project if not provided 
        if new_basis is None:
            new_basis = self.basis.build_subspace_basis_from_states_to_project(states_to_project_out)

        if len(new_basis.states) != len(self.basis.states) - len(states_to_project_out):
            raise IonSimError("The specified new basis dimensionality should match the current basis without the projected states.")

        if self.wavefunction is not None:        
            projected_wavefunction = self.wavefunction[computational_indices] 
            return State(basis = new_basis, density_matrix = projected_density_matrix, wavefunction = projected_wavefunction) 
        else:
            return State.from_density_matrix(new_basis, projected_density_matrix) 

    def trace_out_degree_of_freedom(self, degree_of_freedom: DegreeOfFreedom):
        """Trace out a degree of freedom in the basis and return a new state in a new basis."""
        density_matrix = self.compute_density_matrix_traced_over_degree_of_freedom(degree_of_freedom)
        basis = StandardBasis([dof for dof in self.basis.degrees_of_freedom if dof is not degree_of_freedom])
        return State.from_density_matrix(basis, density_matrix)

    def trace_out_degrees_of_freedom(self, degrees_of_freedom: list[DegreeOfFreedom]):
        """Trace out several degrees of freedom in the basis, one at a time, and return a new state in a new basis. The counterpart of
            from_density_matrix_with_new_components(), which adjoins several degrees of freedom at once."""
        state = self
        for dof in degrees_of_freedom:
            state = state.trace_out_degree_of_freedom(dof)
        return state

    def compute_coherent_displacements(self, motional_dof: DegreeOfFreedom):
        """Compute the coherent displacement (expectation value of the lowering operator) for each angular momentum state."""
        assert(len(self.basis.degrees_of_freedom) == len(self.basis.atomic_structure_dofs) + 1) # TODO: trace out other degrees of freedom
        structure_basis = StandardBasis(self.basis.atomic_structure_dofs)
        lowering = Fock.lowering(len(motional_dof.energy_levels))
        diplacements = []
        for vector in structure_basis.vectors:
            structure_proj = structure_basis.compute_projector_matrix(vector)
            displacement = np.trace(np.kron(structure_proj, lowering).dot(self.density_matrix))
            diplacements.append(displacement)
        return diplacements

    def compute_matrix_observable_expectation(self, observable_operator: Matrix) -> float:
        """ Compute the expectation value of an operator observable, represented by <O>. 

            - Computes via Tr[O rho], where rho is the density matrix. 
            - O and rho must be in compatable bases.

        """
        # Check that observable and density matrix are compatible 
        basis_size = len(self.basis.vectors)
        if observable_operator.shape != (basis_size, basis_size):
            raise IonSimError(f"Observable operator must correspond with a matrix of shape: {(basis_size, basis_size)}.")

        return np.trace(observable_operator.dot(self.density_matrix))

    def compute_operator_observable_expectation(self, observable_operator: Operator) -> float:
        """ Compute the expectation value of an operator observable, represented by <O>. 

            - Computes via Tr[O rho], where rho is the density matrix. 
            - O and rho must be in compatable bases.

        """
        # Check that observable and density matrix are compatible 
        if isinstance(observable_operator, CouplingOperator): 
            if observable_operator.couplings and observable_operator.couplings[0].oscillation_rate != 0.:
                raise IonSimError(f"Observable operator must be a static operator, but oscillation rate is {observable_operator.couplings[0].oscillation_rate}.")

        return self.compute_matrix_observable_expectation(observable_operator.static_matrix) 

    def compute_quadratures(self, enable_squared_quadratures: bool=False, use_partial_trace: bool=False):
        """ Returns quadrature expectation values <x> and <p> for each motional mode in the state. 
            - fails if there are no motional DOFs 
            - returns lists of <x> and <p>; each list element corresponds to 1 motional mode 
            - list order matches DOF order in the state's basis 
            - option to return <x^2> and <p^2>, the expectation of the squared quadrature operators.
        """ 
        x = []        
        p = []        
        if enable_squared_quadratures:
            x2 = []        
            p2 = []        

        # Either compute partial trace on the density matrix or elevate observable to full space 
        # It may be cheaper to compute the expectation value in the full space, depending on problem and problem size  
        if not use_partial_trace :
            full_basis = self.basis

            # For each mode, build the full-space raising and lowering operators  
            for i, mode_i in enumerate(self.basis.motional_modes):
                if not isinstance(mode_i.energy_levels[0], CollectiveMotionalEnergyLevel):
                    raise IonSimError("Quadrature calculation assumes motional mode is in the Fock number state basis.")

                # Enlarge the x and p operators for the current mode 
                Fock_dim = len(mode_i.energy_levels) 
                x_enlarged = full_basis.enlarge_one_dof_matrix(Fock.position(Fock_dim), mode_i) 
                p_enlarged = full_basis.enlarge_one_dof_matrix(Fock.momentum(Fock_dim), mode_i) 

                # Compute expectation values: 
                x.append(self.compute_matrix_observable_expectation(x_enlarged))
                p.append(self.compute_matrix_observable_expectation(p_enlarged))
                if enable_squared_quadratures:
                    x2.append(self.compute_matrix_observable_expectation(x_enlarged @ x_enlarged)) 
                    p2.append(self.compute_matrix_observable_expectation(p_enlarged @ p_enlarged))

        else:
            for i, mode_i in enumerate(self.basis.motional_modes):
                if not isinstance(mode_i.energy_levels[0], CollectiveMotionalEnergyLevel):
                    raise IonSimError("Quadrature calculation assumes motional mode is in the Fock number state basis.")
            
                mode_state = self.motional_state # reset the state  
                # Trace out other modes 
                for j, mode_j in enumerate(self.basis.motional_modes):
                    if i == j:
                        continue 
                    mode_state = mode_state.trace_out_degree_of_freedom(mode_j) 
                assert mode_state is not None
                Fock_dim = len(mode_i.energy_levels) 
                # Compute expectation values: 
                x.append(mode_state.compute_matrix_observable_expectation(Fock.position(Fock_dim)))
                p.append(mode_state.compute_matrix_observable_expectation(Fock.momentum(Fock_dim)))
                if enable_squared_quadratures:
                    x2.append(mode_state.compute_matrix_observable_expectation(Fock.position(Fock_dim) @ Fock.position(Fock_dim)))
                    p2.append(mode_state.compute_matrix_observable_expectation(Fock.momentum(Fock_dim) @ Fock.momentum(Fock_dim)))

        if enable_squared_quadratures:
            return x, p, x2, p2
        else:
            return x, p
                            

    def compute_wigner_distribution(self, x_grid: Vector, p_grid: Vector): 
        """ Computes W(x,p) the Wigner distribution for each motional mode in the basis; assumes a Fock basis for each mode.
            - requires a specification of the x and p grids as 1-dimensional arrays, determines resolution of Wigner distributions. 
            - returns a list of Wigner distributions -> one for each mode. 
            - returns an empty list if there are no modes in the basis.  
            - assumes the motional modes are in the Fock number state basis  
        """  
        from qutip import Qobj, wigner
        wigner_distributions = []

        # For each mode, trace out all other modes  
        for i, mode_i in enumerate(self.basis.motional_modes):
            if not isinstance(mode_i.energy_levels[0], CollectiveMotionalEnergyLevel):
                raise IonSimError("Wigner distribution calculation assumes motional mode is in the Fock number state basis.")

            mode_state = self.motional_state # reset the state  
            assert mode_state is not None

            for j, mode_j in enumerate(self.basis.motional_modes):
                if i == j:
                    continue 
                mode_state = mode_state.trace_out_degree_of_freedom(mode_j) 
            N_fock = len(mode_i.energy_levels) 
            wigner_distributions.append(wigner(Qobj(mode_state.density_matrix, dims=[[N_fock], [N_fock]]), x_grid, p_grid))

        return wigner_distributions 

    def compute_characteristic_functions(self, x_grid: Vector, p_grid: Vector):
        """ Computes characteristic function X(beta) for each motional mode in the basis """ 
        # First compute the Wigner distribution, then use a discrete Fourier Transform to
        #    obtain the characteristic function. 
        dx = np.abs(x_grid[1] - x_grid[0])
        dp = np.abs(p_grid[1] - p_grid[0])
        Nx = len(x_grid)
        Np = len(p_grid)

        re_beta = np.pi * fftshift(np.fft.fftfreq(Np, d=dp))*np.sqrt(2.)
        im_beta = np.pi * fftshift(np.fft.fftfreq(Nx, d=dx))*np.sqrt(2.)

        W_distributions = self.compute_wigner_distribution(x_grid, p_grid)
        characteristic_functions = [np.zeros((len(p_grid), len(x_grid)), dtype=complex) for _ in range(len(self.basis.motional_modes))]

        for i, W in enumerate(W_distributions):
            chi = fftshift(fft(ifftshift(W, axes=0), axis=0), axes=0)
            chi = fftshift(ifft(ifftshift(chi, axes=1), axis=1), axes=1) * Nx 
            characteristic_functions[i] = chi * dx * dp 

        return re_beta, im_beta, characteristic_functions 
