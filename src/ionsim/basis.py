#***************************************************************************************************
# Copyright 2026 National Technology & Engineering Solutions of Sandia, LLC (NTESS).
# Under the terms of Contract DE-NA0003525 with NTESS, the U.S. Government retains certain rights
# in this software.
# Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except
# in compliance with the License. You may obtain a copy of the License at
# http://www.apache.org/licenses/LICENSE-2.0 or in the LICENSE.md file in the root IonSim directory.
#***************************************************************************************************
import numpy as np
from numpy.linalg import multi_dot
from typing import Callable
from functools import wraps 
from scipy.sparse import csr_matrix
from scipy.sparse import kron as skron
from scipy.sparse import issparse
from scipy.sparse import identity as sparse_identity
from itertools import product

from abc import ABC, abstractmethod
from typing import Sequence
from dataclasses import dataclass
import itertools
from functools import cached_property, cache
import functools as ft
from icecream import ic

from ionsim.ionsim_error import IonSimError
from ionsim.degree_of_freedom import DegreeOfFreedom, AtomicStructure, MotionalMode
from ionsim.atomic_internal_energy_level import AtomicInternalEnergyLevel
from ionsim.energy_level import EnergyEigenstate
from ionsim.custom_types import Vector, Matrix
from ionsim.named_operators import Pauli
from ionsim.config import NUMERICAL_EQUIVALENCE_THRESHOLD, NUMERICAL_ERROR_THRESHOLD

def _identity(matrix):
    """ No-op embedding, used when the given degrees of freedom are already the full basis in basis order. """
    return matrix


def _permuted_kron_embedder(full_dims: list[int], order: list[int], n_target_factors: int) -> Callable:
    """ Return a function computing full = P^T kron(matrix, I) P without forming the permutation matrix P, which maps the basis-ordered
            matrix to an ordering given by order. 

        `full_dims` are the dimensions of the tensor factors in the full (basis) ordering. Full Hilbert space has dimension D = prod(dims) 
        `order` lists those factors in the ordering of kron(matrix, I): its first `n_target_factors` entries are the factors `matrix` acts on, in its tensor
            order, and the remaining entries are the factors receiving the identity. The permutation is applied by indexing,
            which costs O(number of nonzero entries) instead of the O(D^3) of multiplying by permutation matrices.
        - example: enlarging a two-qubit matrix with dofs [[dofs[2], dofs[0]] requires dims = [2,2,2] (3-qubits) and order = [2, 0, 1], 
            because order indicates that the operation is on qubits indexed by 2 and 0, while the rest of the indices should be in basis order.  

    """
    target_dim = int(np.prod([full_dims[i] for i in order[:n_target_factors]]))
    rest_dim = int(np.prod([full_dims[i] for i in order[n_target_factors:]]))  # np.prod([]) == 1.0 when all factors are targeted
    # permuted_to_basis[k] is the basis-ordered flat index of the k-th flat index in the permuted ordering. We need
    # the inverse: full[i, j] = permuted[basis_to_permuted[i], basis_to_permuted[j]].
    permuted_to_basis = np.arange(target_dim * rest_dim).reshape(full_dims).transpose(order).reshape(-1)
    basis_to_permuted = np.argsort(permuted_to_basis)

    def embed(matrix: Matrix) -> Matrix:
        if matrix.shape != (target_dim, target_dim):
            raise IonSimError(f'shape {matrix.shape} does not match the expected shape '
                              f'{(target_dim, target_dim)} for the given degrees of freedom.')
        if issparse(matrix):
            permuted = skron(matrix, sparse_identity(rest_dim), format='csr')
            return csr_matrix(permuted[basis_to_permuted][:, basis_to_permuted])
        permuted = np.kron(matrix, np.eye(rest_dim))
        return permuted[np.ix_(basis_to_permuted, basis_to_permuted)]
    return embed


@dataclass(frozen=True, eq=False)
class Basis(ABC):
    """A basis of states."""
    degrees_of_freedom: Sequence[DegreeOfFreedom]

    @property
    @abstractmethod
    def vectors(self):
        """Basis-state vectors."""

    @property
    def atomic_structure_DOFs(self):
        """ Returns list of atomic structure degrees of freedom or empty list if none. """
        return [DOF for DOF in self.degrees_of_freedom if isinstance(DOF, AtomicStructure)]

    @property
    def change_of_basis_matrix(self):
        """The unitary matrix that transforms a vector in this basis to the standard basis."""
        return np.array([vector for vector in self.vectors]).T

    @property
    def is_qubit_basis(self):
        """ Returns true if the basis is a qubit basis """ 
        if all([len(dof.energy_levels) == 2 for dof in self.degrees_of_freedom]):
            return all([
                all([isinstance(level, AtomicInternalEnergyLevel) for level in dof.energy_levels])
                for dof in self.degrees_of_freedom
            ])
        return False 

    @property
    def atomic_structure_dofs(self) -> list[AtomicStructure]:
        """ Returns list of atomic structure degrees of freedom or empty list if none. """
        return [dof for dof in self.degrees_of_freedom if isinstance(dof, AtomicStructure)]

    @property
    def motional_modes(self) -> list[MotionalMode]:
        return [dof for dof in self.degrees_of_freedom if isinstance(dof, MotionalMode)]

    def has_same_dofs(self, other):
        """ Check if equivalent DOFs in a different basis """ 
        if self is other:
            return True
        if len(self.degrees_of_freedom) != len(other.degrees_of_freedom):
            return False
        return all(dof0 is dof1 for dof0, dof1 in zip(self.degrees_of_freedom, other.degrees_of_freedom))

    def transform_vector_to_standard_basis(self, vector: Vector):
        """Transform a vector in this basis to the standard basis."""
        return self.change_of_basis_matrix.dot(vector)

    def transform_vector_from_standard_basis(self, vector: Vector):
        """Transform a vector in the standard basis to this basis."""
        return (self.change_of_basis_matrix.conj().T).dot(vector)

    # TODO: we need to differentiate between "matrix" and "supermatrix" throughout code
    # since this won't work for a process matrix
    def transform_matrix_to_standard_basis(self, matrix: Matrix):
        """Transform a matrix in this basis to the standard basis."""
        return multi_dot([self.change_of_basis_matrix, matrix, self.change_of_basis_matrix.conj().T])

    def transform_matrix_from_standard_basis(self, matrix: Matrix):
        """Transform a matrix in the standard basis to this basis."""
        return multi_dot([self.change_of_basis_matrix.conj().T, matrix, self.change_of_basis_matrix])

    # def transform_supervector_to_standard_basis()
    # def transform_supermatrix_to_standard_basis()

    def compute_wavefunction_from_coefficients(self, coefficients: list[float]):
        """Compute a wavefunction from its basis-state coefficients."""
        assert(len(coefficients) == len(self.vectors)) 
        coefficients = list(np.array(coefficients)/np.linalg.norm(coefficients))
        assert(np.abs(np.abs(np.linalg.norm(coefficients)) - 1) < NUMERICAL_EQUIVALENCE_THRESHOLD)
        return sum([vector*coef for vector, coef in zip(self.vectors, coefficients)])
    
    def compute_density_matrix_from_wavefunction(self, wavefunction: Vector):
        """Compute a density matrix from a wavefunction, i.e., a pure state."""
        assert(len(wavefunction) == len(self.vectors)) 
        error = np.abs(np.abs((wavefunction.conj().T).dot(wavefunction)) - 1)
        if error > NUMERICAL_ERROR_THRESHOLD:
            raise IonSimError(f'Numerical error of {error} is greater than NUMERICAL_ERROR_THRESHOLD.')
        # assert(np.abs(np.abs((wavefunction.conj().T).dot(wavefunction)) - 1) < NUMERICAL_ERROR_THRESHOLD)
        return np.outer(wavefunction, wavefunction.conj().T)
    
    def compute_supervector_from_density_matrix(self, density_matrix: Matrix): # TODO: generalize for any basis
        """Compute a column-stacked supervector from a density matrix."""
        assert(density_matrix.shape == (len(self.vectors), len(self.vectors))) # TODO: replace with IonSimError

        return (density_matrix.T).flatten()
    
    def compute_density_matrix_from_supervector(self, supervector: Vector): # TODO: generalize for any basis
        """Compute a process matrix from a column-stacked supervector."""
        dimension = len(self.vectors)
        assert(len(supervector) == dimension**2) 
        return (supervector.reshape(dimension, dimension)).T

    def compute_projector_matrix(self, basis_vector: Vector):
        """Compute the projector matrix onto a basis vector."""
        return self.compute_density_matrix_from_wavefunction(basis_vector)

    def project_superoperator(self, superoperator: Matrix, indices_to_project_into: list[int]) -> Vector: 
        """Project a superoperator to a lower-dimensional subspace"""
        superoperator_indices = [i + j*len(self.states)  # column-wise superoperator convention
            for j in indices_to_project_into 
            for i in indices_to_project_into] 
        return superoperator[np.ix_(superoperator_indices, superoperator_indices)]

    def compute_superoperator_from_unitary_operator(self, unitary_operator: Matrix):
        """Compute a superoperator from a unitary operator in the column-stacked representation."""
        #TODO: should this function reflect the choice of basis?
        return np.kron(unitary_operator.conj(), unitary_operator)
    
    def create_superoperator_function_from_unitary_operator_function(self, unitary_operator_function: Callable):
        """Create a superoperator function from a unitary operator function in the column-stacked representation."""
        @wraps(unitary_operator_function)
        def wrapper(*args, **kwargs):
            return self.compute_superoperator_from_unitary_operator(unitary_operator_function(*args, **kwargs))
        return wrapper

    # TODO: change name to array since it works for vectors too. We use it for both row and columns vectors.
    def enlarge_matrix(self, matrix: Matrix, target_dofs: Sequence[DegreeOfFreedom]):
        """ Enlarge a matrix acting on some degrees of freedom to act on all degrees of freedom in the basis.

            The tensor-product ordering of `matrix` is given by `target_dofs`: `target_dofs[0]` is the (left-most) factor. 
            The degrees of freedom need not be adjacent in the basis, nor in basis order. 

            For example, a two-qubit gate (U) with target_dofs = [dofs[3], dofs[0]] treats qubit 3 as U's first factor and qubit 0 as its second.
            
            Identity is applied to all degrees of freedom not listed. 
        """
        return self._embedding_function(target_dofs)(matrix)

    def enlarge_matrix_function(self, matrix_function: Callable, target_dofs: Sequence[DegreeOfFreedom]):
        """ Enlarge the dimension of a matrix function with some degrees of freedom to include all degrees of freedom in the basis.

            The degrees of freedom are checked, and the index permutation is computed once when this method is called 
                rather than on every call of the returned function.
        """
        return self._wrap_with_embedding(matrix_function, self._embedding_function(target_dofs))

    def _dof_indices(self, target_dofs: Sequence[DegreeOfFreedom]) -> list[int]:
        """ Positions in this basis of `target_dofs` (matched by identity), with validation."""
        if len(target_dofs) == 0:
            raise IonSimError('At least one degree of freedom must be given to enlarge a matrix.')
        indices = []
        for target_dof in target_dofs:
            matches = [i for i, dof in enumerate(self.degrees_of_freedom) if dof is target_dof]
            if not matches:
                raise IonSimError(f'Degree of freedom {target_dof!r} is not in the basis.')
            indices.append(matches[0])
        if len(set(indices)) != len(indices):
            raise IonSimError('Each degree of freedom may appear at most once when enlarging a matrix.')
        return indices

    def _embedding_function(self, target_dofs: Sequence[DegreeOfFreedom], superoperator: bool = False) -> Callable:
        """ Return a function mapping an operator on `target_dofs` (in that tensor order) to one on the full basis.

            With `superoperator=False` the operator acts on state vectors (factors: one per degree of freedom). With
            `superoperator=True` it acts on column-stacked density matrices: vec(rho)[i + D*j] = rho[i, j] has flat index
            j*D + i, so its tensor factors are column index of each dof, then row index of each dof. 
        """
        n_dofs = len(self.degrees_of_freedom)
        indices = self._dof_indices(target_dofs)
        if indices == list(range(n_dofs)):
            return _identity
        dims = [len(dof.energy_levels) for dof in self.degrees_of_freedom]
        rest = [i for i in range(n_dofs) if i not in indices]
        if superoperator:
            order = indices + [n_dofs + i for i in indices] + rest + [n_dofs + i for i in rest]
            return _permuted_kron_embedder(dims + dims, order, n_target_factors=2*len(indices)) 
        if len(indices) == 1:
            # Keep the existing single-dof path so single-dof results are unchanged from before (note it skips the
            # shape check of _permuted_kron_embedder)
            target_dof = target_dofs[0]
            return lambda matrix: self.enlarge_one_dof_matrix(matrix, target_dof)
        return _permuted_kron_embedder(dims, indices + rest, n_target_factors=len(indices)) 

    @staticmethod
    def _wrap_with_embedding(function: Callable, embed: Callable) -> Callable:
        """Compose `embed` with a matrix-valued `function`, returning `function` itself when no embedding is needed."""
        if embed is _identity:
            return function
        @wraps(function)
        def wrapper(*args, **kwargs):
            return embed(function(*args, **kwargs))
        return wrapper

    def enlarge_superoperator(self, superoperator: Matrix, target_dofs: Sequence[DegreeOfFreedom]):
        """ Enlarge a superoperator acting on some degrees of freedom to act on all degrees of freedom in the basis.

            `superoperator` acts on column-stacked density matrices of the subsystem `target_dofs`, in the same convention
            as `compute_supervector_from_density_matrix` and `compute_superoperator_from_unitary_operator` (S = U^* ⊗ U),
            with the subsystem's tensor ordering given by `target_dofs` as in `enlarge_matrix`. The identity channel is
            applied to all degrees of freedom not listed.
        """
        return self._embedding_function(target_dofs, superoperator=True)(superoperator)

    def enlarge_superoperator_function(self, superoperator_function: Callable, target_dofs: Sequence[DegreeOfFreedom]):
        """ Enlarge a superoperator function acting on some degrees of freedom to act on all degrees of freedom in the basis.
            See `enlarge_superoperator`. The degrees of freedom are validated, and the index permutation is computed, once. """
        return self._wrap_with_embedding(superoperator_function, self._embedding_function(target_dofs, superoperator=True))

    def enlarge_one_dof_matrix(self, matrix: Matrix, target_dof: DegreeOfFreedom):
        """Enlarge the dimension of an matrix with one degree of freedom to include all degrees of freedom in the basis."""
        sparse = isinstance(matrix, csr_matrix) # TODO: use better design to aviod this isinstance
        if sparse: 
            kron = skron
            large_matrix = csr_matrix(([1], ([0], [0])), shape=(1, 1))
        else:
            kron = np.kron
            large_matrix = np.array([1])
        for dof in self.degrees_of_freedom:
            if dof is target_dof:
                large_matrix = kron(large_matrix, matrix)
            else:
                # large_matrix = kron(large_matrix, np.eye(matrix.shape[0]))
                large_matrix = kron(large_matrix, np.eye(len(dof.energy_levels)))
        if sparse:
            return csr_matrix(large_matrix)
        else:
            return large_matrix

    def _check_if_pauli_basis(self):
        """Check if the basis has one degree of freedom with two atomic internal energy levels."""
        if len(self.degrees_of_freedom) == 1:
            self._check_if_qubit_basis()
        else:
            raise IonSimError('The basis must have one degree of freeedom.')

    def _check_if_qubit_basis(self):
        """Check if the basis has two atomic internal energy levels in each degree of freedom."""
        if self.is_qubit_basis:
            return 
        raise IonSimError('The basis must have two atomic internal energy levels in each degree of freedom.')

    def change_basis_of_vector(self, vector: Vector, new_basis: 'Basis'):
        """Change the basis of a vector."""
        standard_vector = self.transform_vector_to_standard_basis(vector)
        return new_basis.transform_vector_from_standard_basis(standard_vector)

    def change_basis_of_matrix(self, matrix: Matrix, new_basis: 'Basis'):
        """Change the basis of a matrix."""
        standard_matrix = self.transform_matrix_to_standard_basis(matrix)
        return new_basis.transform_matrix_from_standard_basis(standard_matrix)


@dataclass(frozen=True, eq=False)
class StandardBasis(Basis):
    """A basis of energy eigenstates of a non-interacting Hamiltonian."""

    @cached_property
    def states(self): # TODO: consider renaming this "energy_eigenstates."
        """The energy eigenstates of the non-interacting Hamiltonian in this basis."""
        components_list = list(itertools.product(*[dof.energy_levels for dof in self.degrees_of_freedom]))
        return [EnergyEigenstate(list(components)) for components in components_list]

    @property
    def vectors(self):
        """Basis-state vectors corresponding to the energy eigenstates."""
        return list(np.eye(len(self.states)))

    @property
    def atomic_basis(self):
        if self.atomic_structure_dofs:
            return StandardBasis(self.atomic_structure_dofs) 
        return None

    @property
    def motional_basis(self):
        if self.motional_modes:
            return StandardBasis(self.motional_modes) 
        return None

    def build_subspace_basis_from_states_to_project(self, states_to_project_out: list[EnergyEigenstate]): 
        """ Builds a subspace from a larger Hilbert space with states projected out """  
        states_to_keep = [s for s in self.states if s not in states_to_project_out]
        # Components for each state in the list of states to keep
        components = [state.components for state in states_to_keep]
        # Get list of levels to keep for each DOF 
        levels_to_keep_in_dofs = [list(col) for col in zip(*components)]
        assert len(levels_to_keep_in_dofs) == len(self.degrees_of_freedom)
        new_dofs = [self._filter_levels(levels, dof, False) for levels, dof in zip(levels_to_keep_in_dofs, self.degrees_of_freedom)]
        return StandardBasis(new_dofs)

    def build_subspace_basis_from_levels_to_project(self, levels: list): 
        """ Builds a basis after projecting a list of levels from a larger hilbert space"""
        new_dofs = [self._filter_levels(levels, dof, True) for dof in self.degrees_of_freedom]
        return StandardBasis(new_dofs)

    @staticmethod
    def _filter_levels(levels: list, dof: DegreeOfFreedom, remove_levels: bool) -> DegreeOfFreedom:
        """ Creates a new degree of freedom using a subset of levels for a projection """ 
        if remove_levels:
            levels_to_keep = [l for l in dof.energy_levels if l not in levels]
        else:
            levels_to_keep = [l for l in dof.energy_levels if l in levels]

        if isinstance(dof, AtomicStructure):
            return AtomicStructure(levels_to_keep, dof.atomic_mass, dof.atomic_charge, dof.name) 
        elif isinstance(dof, MotionalMode):
            return MotionalMode(levels_to_keep, dof.name) 
        else:
            raise IonSimError(f"Levels to project must refer to levels from a motional mode or atomic structure DOF.")

    @cached_property
    def state_indices(self) -> dict:
        """ Index of each basis state in the basis."""
        return {state: index for index, state in enumerate(self.states)}
   
 
@dataclass(frozen=True, eq=False)
class PauliProductBasis(Basis):
    """ A basis in the N-qubit Pauli group, which forms an orthonormal basis for the Hilbert-Schmidt space of d^2 x d^2 operators.  
        - Basis vectors are basis operators in the Pauli group, which span d^2 unique d x d operators. 
        - This basis is over-specified/complete with respect to d x d states.  
    """
    degrees_of_freedom: list[AtomicStructure]

    def __post_init__(self):
        self._check_if_qubit_basis()

    @staticmethod
    @cache
    def _vectors_by_dof_size(count):
        return [(op.T).flatten()/(2**(0.5*count)) for op in (Pauli.product_operators(count)).values()] 

    @property
    def vectors(self) -> list[Vector]:
        """ Normalized basis vectors corresponding to vectorized (column-wise flattened) Pauli operator products: vec(P_i)/sqrt(2^{N}) """
        return self._vectors_by_dof_size(len(self.degrees_of_freedom))

    @property
    def vector_labels(self):
        """ Returns list of labels corresponding to each Pauli product operator basis vectors, e.g. "XIY" for 3 qubits. """  
        single_qubit_pauli_vector = Pauli.vector_as_string 
        N = len(self.degrees_of_freedom)
        pauli_op_labels  = ["".join(label) for label in product(single_qubit_pauli_vector, repeat = N)]
        return pauli_op_labels

    @property
    def vectors_with_labels(self):
        return dict(zip(self.vector_labels, self.vectors))

    def index_of_label(self, label: str):
        try:
            return self.vector_labels.index(label)
        except ValueError as exc:
            raise IonSimError(f"Label {label} not in Pauli product basis levels. Expected element in {self.vector_labels}") from exc

    def vector_from_label(self, label:str) -> Vector: 
        return self.vectors[self.index_of_label(label)]

    def label_of_pauli_transfer_matrix_element(self, i: int, j: int):
        """ Returns Pauli operator label corresponding to the R[i,j] for a Pauli transfer matrix R """
        return self.vector_labels[i], self.vector_labels[j]

    def indices_of_pauli_transfer_matrix_from_labels(self, label_i: str, label_j: str):
        """ Returns Pauli transfer matrix indices i,j corresponding to R[i,j] from corresponding label strings """
        return self.index_of_label(label_i), self.index_of_label(label_j)

    @staticmethod
    def pauli_to_symplectic(pauli_label: str):
        """ Converts Pauli operator bit string label """ 
        encoding = {'I': (0,0), 'X': (1,0), 'Y': (1,1), 'Z': (0,1)}
        a = [encoding[p][0] for p in pauli_label]
        b = [encoding[p][1] for p in pauli_label]
        return np.array(a + b, dtype=int)

    @property
    def walsh_hadamard_transformation_matrix(self, include_normalization: bool=True) -> Matrix:
        """ Walsh-Hadamard transformation matrix for transforming between Pauli transfer matrix (PTM) 
             eigenvalues and Pauli channel error rates. 

                    W_{m,n} = (-1)^phi(m, n)   , parity phi(m,n) = 0 if P_m, P_n commute and 1 if they anticommute.  
            
                    such that lambda = W @ q. 

            - lambda is a vector of PTM eigenvalues (fidelities), describing how well a Pauli observable is preserved in the process.
            - q is a vector of Pauli channel error rates. 

        """
        size = len(self.vectors) # d^2        
        W = np.zeros((size, size))
 
        # Convert pauli labels to binary representation 
        symplectic_encodings = np.array([self.pauli_to_symplectic(label) for label in self.vector_labels])
        N = len(self.degrees_of_freedom)

        A, B = symplectic_encodings[:, :N], symplectic_encodings[:, N:]

        # Compute phi(m,n) via matrix multiplication mod 2         
        Phi = (A @ B.T + B @ A.T) % 2  # matrix of integer -1, +1 values 

        W = ((-1)**Phi).astype(float)
        if include_normalization:
            # W is normalized by d^2
            W *= 1./float(size)
        return W 

    def superoperator_to_pauli_transfer_matrix(self, superoperator: Matrix, superoperator_basis: StandardBasis) -> Matrix:
        """ Converts a superoperator to a Pauli Transfer Matrix via a change-of-basis unitary transformation:

            R = U S U^{dagger}

            R is the Pauli Transfer Matrix  
            U is a unitary change-of-basis matrix ,defined as U_(mu, :) = vec(P_{mu})*  
            S is the input superoperator 
        """
        if isinstance(superoperator_basis, PauliProductBasis):
            return superoperator 

        if not isinstance(superoperator_basis, StandardBasis):
            raise IonSimError(f"Gate input should be in the Standard Basis. Other transformations are not yet implemented in IonSim.") 
        assert superoperator.shape == (len(self.vectors), len(self.vectors))
        # Get change of basis matrix 
        U = np.array(self.vectors).conj() 
        # If S represents a completely positive, trace-preserving (CPTP) map, R will be purely real. 
        pauli_transfer_matrix = U @ superoperator @ (U.T).conj()
        return pauli_transfer_matrix 


@dataclass(frozen=True, eq=False)
class ZPauliBasis(StandardBasis):
    """A basis in which the basis states correspond to the (plus/minus) eigenstates of the z-Pauli spin matrix."""
    degrees_of_freedom: list[AtomicStructure]

    def __post_init__(self):
        # self._check_if_pauli_basis() # TODO: should we only allow for one degree of freedom here?
        self._check_if_qubit_basis()

@dataclass(frozen=True, eq=False)
class XPauliBasis(Basis):
    """A basis in which the basis vectors correspond to the (plus/minus) eigenstates of the x-Pauli spin matrix."""
    degrees_of_freedom: list[AtomicStructure]

    def __post_init__(self):
        # self._check_if_pauli_basis() # TODO: should we only allow for one degree of freedom here?
        self._check_if_qubit_basis()

    @property
    def vectors(self):
        """Eigenstate vectors of the x-Pauli spin matrix, expressed in the z-Pauli basis."""
        plus = 1/np.sqrt(2)*np.array([1, 1])
        minus = 1/np.sqrt(2)*np.array([1, -1])
        if len(self.degrees_of_freedom) == 1:
            return [plus, minus]
        pairs = list(itertools.product(*[[plus, minus] for dof in self.degrees_of_freedom]))
        return [np.kron(*pair) for pair in pairs]


@dataclass(frozen=True, eq=False)
class YPauliBasis(Basis):
    """A basis in which the basis vectors correspond to the (plus/minus) eigenstates of the x-Pauli spin matrix."""
    degrees_of_freedom: list[AtomicStructure]

    def __post_init__(self):
        # self._check_if_pauli_basis() # TODO: should we only allow for one degree of freedom here?
        self._check_if_qubit_basis()

    @property
    def vectors(self):
        """Eigenstate vectors of the y-Pauli spin matrix, expressed in the z-Pauli basis."""
        plus = 1/np.sqrt(2)*np.array([1, 1j])
        minus = 1/np.sqrt(2)*np.array([1, -1j])
        if len(self.degrees_of_freedom) == 1:
            return [plus, minus]
        pairs = list(itertools.product(*[[plus, minus] for dof in self.degrees_of_freedom]))
        return [np.kron(*pair) for pair in pairs]

@dataclass(frozen=True, eq=False)
class XPauliAndFockBasis(Basis):
    """A basis in which the basis vectors correspond to the (plus/minus) eigenstates of the x-Pauli spin matrix and Fock states."""

    @property
    def vectors(self):
        """Eigenstate vectors of the x-Pauli spin matrix, expressed in the z-Pauli basis."""
        plus = 1/np.sqrt(2)*np.array([1, 1])
        minus = 1/np.sqrt(2)*np.array([1, -1])
        groups = list(itertools.product(
            *[
                [plus, minus] if dof in self.atomic_structure_dofs else
                [np.eye(len(dof.energy_levels))[i] for i in range(len(dof.energy_levels))]
                for dof in self.degrees_of_freedom
            ]
        ))
        return [ft.reduce(np.kron, group) for group in groups]

    @property
    def atomic_basis(self):
        if self.atomic_structure_dofs:
            return XPauliBasis(self.atomic_structure_dofs) 
        return None

    @property
    def motional_basis(self):
        if self.motional_modes:
            return StandardBasis(self.motional_modes) 
        return None
