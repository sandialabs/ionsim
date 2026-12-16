#***************************************************************************************************
# Copyright 2026 National Technology & Engineering Solutions of Sandia, LLC (NTESS).
# Under the terms of Contract DE-NA0003525 with NTESS, the U.S. Government retains certain rights
# in this software.
# Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except
# in compliance with the License. You may obtain a copy of the License at
# http://www.apache.org/licenses/LICENSE-2.0 or in the LICENSE.md file in the root IonSim directory.
#***************************************************************************************************

from dataclasses import dataclass
import numpy as np
from scipy.sparse import csr_matrix
from typing import Callable
from functools import cached_property

from ionsim.basis import StandardBasis
from ionsim.degree_of_freedom import AtomicStructure 
from ionsim.operators import Operator, Coupling, EnergyShift, GeneralOperator, EnergyShiftOperator, CouplingOperator 
from ionsim.custom_types import Vector, Matrix, SparseMatrix, AnyMatrix
from ionsim.custom_math import matrix_AYB_multiply_to_superoperator, solve_time_evolution_equation
from ionsim.ionsim_error import IonSimError
from ionsim.multi_operator import MultiOperator, to_MultiOperator
from ionsim.hamiltonian import Hamiltonian
from ionsim.atomic_internal_energy_level import AtomicInternalEnergyLevel, SinkLevel
from ionsim.atomic_internal_energy_level import compute_multipole_amplitude, electric_multipole_order, reduced_matrix_element_sign
from ionsim.config import NUMERICAL_EQUIVALENCE_THRESHOLD


@dataclass(frozen=True, eq=False)
class Dissipator:
    """Class for dissipator object which implements dissipative phenomena in the context of open quantum systems. 

        D(t) rho = sum_k ( L_k(t) rho L_k(t)^dagger - 1/2 { L_k(t)^dagger L_k(t), rho } )

        operators: the Lindblad operators. Each entry is one Lindblad operator L_k: either a MultiOperator or a plain Operator, 
            which is wrapped as a single-term MultiOperator. 

        The list of operators may mix both. `operators` keeps exactly what was passed in.
        rotating_frame_energies: the frame of the Lindblad operators. Multi entries must use the same frame.
        sparse: whether to use sparse matrices; composite entries must use the same setting.
    """
    basis: StandardBasis
    operators: list[MultiOperator | Operator]
    rotating_frame_energies: list[float]
    sparse: bool = False

    def __post_init__(self):
        # Check frame shifts are compatible 
        if len(self.rotating_frame_energies) != self.size:
            raise IonSimError(f"Rotating_frame_energies has {len(self.rotating_frame_energies)} entries, but the basis has {self.size} states.")

        # Check Lindblad operators share the same basis  
        frame = np.asarray(self.rotating_frame_energies, dtype=float)
        for index, entry in enumerate(self.operators):
            if isinstance(entry, Operator):
                # Check basis matching 
                if not self.basis.has_same_dofs(entry.basis): 
                    raise IonSimError(f"Lindblad operator {index} ({type(entry).__name__}) does not live in the dissipator's basis.")
            elif isinstance(entry, MultiOperator):
                if entry.size != self.size:
                    raise IonSimError(f"Lindblad operator {index} ({type(entry).__name__}) has size {entry.size}, expected {self.size}.")
                if entry.sparse != self.sparse:
                    raise IonSimError(f"Lindblad operator {index} has sparse={entry.sparse}, but the dissipator has sparse={self.sparse}.")
                if not np.allclose(np.asarray(entry.rotating_frame_energies, dtype=float), frame, rtol=NUMERICAL_EQUIVALENCE_THRESHOLD, atol=0.):
                    raise IonSimError(f"Lindblad operator {index} ({type(entry).__name__}) uses a different rotating frame than "
                                      f"the dissipator; all Lindblad operators of a dissipator must share its frame.")
            else:
                raise IonSimError(f"Lindblad operator {index} must be an Operator or a MultiOperator, got {type(entry).__name__}.")

    @property
    def size(self):
        return len(self.basis.states)

    @property
    def is_time_independent(self) -> bool:
        """ True when every Lindblad operator is time independent up to a global phase (which cancels in D(t) rho). """
        return all(lindblad_operator.is_time_independent_up_to_phase for lindblad_operator in self.lindblad_operators)

    @cached_property
    def lindblad_operators(self) -> list[MultiOperator]:
        """ The Lindblad operators as MultiOperator (composites): MultiOperator entries unchanged, each plain Operator wrapped as a
            single-term MultiOperator in the dissipator's frame. 
        """
        return [entry if isinstance(entry, MultiOperator) else to_MultiOperator(entry, self.rotating_frame_energies, self.sparse)
                #else MultiOperator(self.basis, [entry], self.rotating_frame_energies, self.sparse)
                for entry in self.operators]

    @staticmethod
    def lindblad_matrix_to_superoperator(L_matrix: AnyMatrix) -> AnyMatrix:
        """ Method to convert a Lindblad operator in matrix form (N x N) to a superoperator (N^2 x N^2) 
            for matrix-vector multiplication on a flattened density matrix (shape: N^2 x 1) 
    
            Lindblad master equation contains Lindblad operators {L} with 3 contributions:
            1. L rho L^†
            2. -1/2 L^† L rho 
            3. -1/2 rho L^† L 
    
            - assumes any decay rates have been lumped into definition of L matrix.
    
            For matrix-matrix operations, the mapping to the (column-stacked) superoperator (y) is: 
            A rho --> (I kron A) y  
            rho A --> (A^{T} kron I) y  
            A rho B --> (B^{T} kron A) y 
        """
        LdaggerL = np.conj(L_matrix.T) @ L_matrix # L^† L: 

        superoperator = matrix_AYB_multiply_to_superoperator(A = LdaggerL, B = None) 
        superoperator += matrix_AYB_multiply_to_superoperator(A = None, B = LdaggerL) 
        superoperator *= -0.5
    
        superoperator += matrix_AYB_multiply_to_superoperator(L_matrix, np.conjugate(L_matrix.T)) 
        return superoperator 

    @cached_property
    def lindblad_matrix_functions(self) -> list[Callable]:
        """Creates and stores a list of callables that return (N x N) matrices as a function of time. 
            Each callable corresponds to a lindblad operator in the interaction picture, which may contain time-dependence
            as a result of frame shifting and modulation functions. 

            Defines and returns a list of callables as a function of time
        """
        return [lindblad_operator.get_matrix for lindblad_operator in self.lindblad_operators]

    @cached_property
    def build_superoperator_matrix_function(self) -> Callable:
        """Creates N^2 x N^2 matrix representation of each Lindblad operator's action on a N^2 x 1 superoperator (y) from NxN density matrix (rho): 
                Dissipator acting on supervector from Lindblad operator i (L_i): d_i(t)y <==> L_i(t) rho L†_i(t) - 1/2 { L†_i(t) L_i(t) , rho }  

            Returns the sum of the dissipators: D(t) = sum_i d_i (t) 
        """
        # Transform to dissipator form for superoperator matrix-vector multiplication.  
        def _dissipator_matrix_function(t: float):
            if self.sparse:
                d_matrix = csr_matrix(([0], ([0], [0])), shape=(self.size**2, self.size**2), dtype='complex') 
            else:
                d_matrix = np.zeros((self.size**2, self.size**2), dtype=complex)

            for L_i in self.lindblad_matrix_functions:
                d_matrix += self.lindblad_matrix_to_superoperator(L_i(t))
            return d_matrix

        return _dissipator_matrix_function 

    def get_matrix(self, t: float):
        """ Gets matrix form of dissipator at time t. """ 
        return self.build_superoperator_matrix_function(t)


@dataclass(frozen=True, eq=False)
class DissipatorSpontaneousEmission(Dissipator):
    """Subclass for including spontaneous emission dynamics for a known atomic structure."""

    @classmethod
    def from_atomic_structure_data(cls, basis: StandardBasis, ground_levels: list[AtomicInternalEnergyLevel],
                                   excited_levels: list[AtomicInternalEnergyLevel], frame_energies: list[float] | None = None,
                                   sparse: bool = False, select_dofs: list[AtomicStructure] | None = None, decay_to_sink: bool = False, 
                                   multipole_orders: dict[tuple[str, str], int] | None = None, coherent_channels: bool = False):
        """Build the spontaneous-emission dissipator for decay from excited_levels to ground_levels.

        One Lindblad operator sqrt(Gamma_{e->g,q}) |g><e| is created per decay path (excited level e, ground level g,
        polarization q), in every selected AtomicStructure DOF. The rate of each path is exact:

            Gamma_{e->g,q} = (branching ratio of g's manifold) / (lifetime of e) * |<e| T^(k)_q |g>|^2 (2 J_e + 1) / (2 J_g + 1)

        where <e| T^(k)_q |g> is compute_multipole_amplitude of rank k in units of <J_g||T^(k)||J_e> (same magnitude as
        <g| T^(k)_{-q} |e>), q = m_e - m_g, and q runs over -k..k. Summed over every sublevel of a ground manifold and over q, the factor after the branching ratio is
        exactly 1 for any k, so the rates do not depend on which levels are included.

        The lifetime is the level's total lifetime (all decay channels, as measured), and branching ratios are fractions
        of that total decay. Decay to states that are not included (omitted sublevels, manifolds outside the basis) 
        is not modeled by default, so the excited level decays more slowly than 1/lifetime. With decay_to_sink=True, that remaining decay,
        1/lifetime - (sum of modeled rates), goes to the DOF's SinkLevel instead, so every excited level decays at
        exactly 1/lifetime. Build the structure with AtomicStructure.from_species(..., include_sink=True).
        A level without branching_ratios is assumed to decay only to its one ground manifold, so only decay to omitted
        sublevels of that manifold reaches the sink. For levels with several decay channels, such as Rydberg states,
        give branching_ratios for the modeled manifolds, so the rest of the decay goes to the sink.

        Decay channels come from the excited level's branching_ratios, keyed by the ground manifold's term symbol.
        Ground manifolds missing from branching_ratios are not decay channels of that level. An excited level with no
        branching_ratios is assumed to decay entirely to a single ground manifold, and an error is raised if the
        ground levels span more than one manifold it could decay to.

        Each decay channel (excited manifold -> ground manifold) is electric dipole (E1, k = 1) or quadrupole (E2, k = 2).
        By default the order follows parity, taken as (-1)^L: E1 if the parity changes (e.g. P -> S), E2 if it does not
        (e.g. D5/2 -> S1/2 in Ca+ or Yb+). Levels without L (j1l2 coupling) are assumed to decay by E1. Set the order
        of any channel explicitly with multipole_orders. A decay listed in branching_ratios with no paths of its order
        (e.g. an E3 decay) raises an error.

        Separate operators per path is the secular approximation: coherences between decay paths that emit the
        same polarization are dropped. This is accurate when those transition frequencies differ by much more than
        the decay rate, but not for nearly degenerate excited sublevels (e.g. Zeeman sublevels at very low field).

        coherent_channels=True instead builds one operator per decay channel (DOF, ground manifold, multipole order k,
        emitted polarization q), summing the signed amplitudes of every (e, g) path of that channel:

            L_{k,q} = sum_{e, g} sign(<J_g||T^(k)||J_e>) <g| T^(k)_q |e> sqrt( (branching ratio) / (lifetime of e) (2 J_e + 1) / (2 J_g + 1) ) |g><e|

        Each element has the same magnitude as the corresponding secular operator, so sum_{k,q} L^dagger L has the same
        diagonal (the decay rates). The relative signs keep the interference between paths that emit the same photon,
        which the secular operators drop. Adiabatic elimination of far-detuned excited states needs interference information.

        Args:
            basis: The system basis.
            ground_levels: Levels that excited levels may decay to. Matched to each DOF's levels by name.
            excited_levels: Levels that decay. Each needs a lifetime (s). Matched to each DOF's levels by name.
            frame_energies: Rotating-frame energies of the basis states; zeros (the lab frame) if omitted.
            sparse: Whether to use sparse matrices.
            select_DOFs: AtomicStructure DOFs of the basis to add decay to; all of them if omitted. Every selected
                DOF must contain all of the given levels.
            decay_to_sink: Send decay that does not reach the given ground levels to each DOF's SinkLevel. With this set,
                ground_levels may be empty (all decay goes to the sink).
            multipole_orders: Optional {(excited term symbol, ground term symbol): 1 or 2} overriding the parity-based
                multipole order of a decay channel, e.g. {('[3/2]1/2', 'D3/2'): 1}.
            coherent_channels: One operator per (ground manifold, k, q) channel with signed amplitudes (see above)
                instead of one per manifold-to-manifold path.
        """
        if frame_energies is None:
            frame_energies = [0.] * len(basis.states)

        if select_dofs is None:
            dof_list = basis.atomic_structure_dofs
        else:
            dof_list = select_dofs
            if any(not any(dof is basis_dof for basis_dof in basis.degrees_of_freedom) for dof in dof_list):
                raise IonSimError("Every DOF in select_DOFs must be an AtomicStructure degree of freedom of the basis.")
        if not dof_list:
            raise IonSimError("The basis has no AtomicStructure degrees of freedom to add spontaneous emission to.")

        lindblad_operators = []
        for dof in dof_list:
            dimension = len(dof.energy_levels)
            level_index = {level.name: index for index, level in enumerate(dof.energy_levels)}
            missing = [level.name for level in [*ground_levels, *excited_levels] if level.name not in level_index]
            if missing:
                raise IonSimError(f"Levels {missing} are not in the degree of freedom {dof.name or ''}. "
                                  f"Use select_dofs to choose which atomic structures to add decay to.")
            # Use this DOF's own level objects, so ions built separately (or at different fields) are handled correctly.
            ground = [dof.energy_levels[level_index[level.name]] for level in ground_levels]
            excited = [dof.energy_levels[level_index[level.name]] for level in excited_levels]
            if decay_to_sink:
                sinks = [index for index, level in enumerate(dof.energy_levels) if isinstance(level, SinkLevel)]
                if len(sinks) != 1:
                    raise IonSimError(f"decay_to_sink requires exactly one SinkLevel in each selected dof, found {len(sinks)}. "
                                      f"Build the structure with AtomicStructure.from_species(..., include_sink=True).")

            channels = {}  # (ground term symbol, k, q) -> coherent lowering matrix of this DOF
            def add_decay(to_index: int, from_index: int, rate: float):
                """ Appends list of lindblad operators """ 
                lowering_matrix = np.zeros((dimension, dimension))
                lowering_matrix[to_index, from_index] = np.sqrt(rate)
                lindblad_operators.append(CouplingOperator.from_matrix(basis, basis.enlarge_matrix(lowering_matrix, [dof]), 0.))

            for e_level in excited:
                # Compute decay amplitude and then rate |amp|^2 for each decay pathway 
                amplitudes = cls._decay_amplitudes(e_level, ground, require_paths=not decay_to_sink, multipole_orders=multipole_orders)
                rates = [(g_level, abs(amplitude)**2) for g_level, _, _, amplitude in amplitudes]
                if coherent_channels:
                    # Bookkeep decays by signed amplitude
                    for g_level, k, q, amplitude in amplitudes:
                        matrix = channels.setdefault((g_level.term_symbol, k, q), np.zeros((dimension, dimension)))
                        matrix[level_index[g_level.name], level_index[e_level.name]] += amplitude
                else:
                    # Bookkeep decays by rate 
                    for g_level, rate in rates:
                        add_decay(level_index[g_level.name], level_index[e_level.name], rate)

                if decay_to_sink:
                    remaining = 1. / e_level.lifetime - sum(rate for _, rate in rates)
                    if remaining > NUMERICAL_EQUIVALENCE_THRESHOLD / e_level.lifetime:
                        add_decay(sinks[0], level_index[e_level.name], remaining)

            for matrix in channels.values():
                if np.any(np.abs(matrix) > 0.):
                    lindblad_operators.append(CouplingOperator.from_matrix(basis, basis.enlarge_matrix(matrix, [dof]), 0.))

        return cls(basis, lindblad_operators, frame_energies, sparse)

    @staticmethod
    def _decay_amplitudes(e_level: AtomicInternalEnergyLevel, ground_levels: list[AtomicInternalEnergyLevel],
                          require_paths: bool = True, multipole_orders: dict[tuple[str, str], int] | None = None) -> list[tuple]:
        """ A list of tuples -- signed decay amplitudes (1/sqrt(s)) from e_level, one tuple (ground level, k, q, amplitude) per path, with
            |amplitude|^2 the partial decay rate of that path (see from_atomic_structure_data).

            Raises if there are no paths and require_paths is True. 
        """
        lifetime = e_level.lifetime
        if not isinstance(lifetime, (int, float)) or lifetime <= 0:
            raise IonSimError(f"Excited level {e_level.name} needs a positive lifetime (s) for spontaneous emission, got {lifetime!r}.")

        # Allowed paths, grouped by ground manifold. The fraction of e's decay into a complete manifold sums to 1 for any rank k.
        paths = {}  # term symbol -> list of (ground level, fraction)
        orders = {}  # term symbol -> multipole order used for that channel
        for g_level in ground_levels:
            k = _decay_multipole_order(e_level, g_level, multipole_orders)
            orders[g_level.term_symbol] = k
            sign = reduced_matrix_element_sign(g_level, e_level, k)
            for q in range(-k, k + 1):
                amplitude = compute_multipole_amplitude(g_level, e_level, k, q)
                if abs(amplitude) > NUMERICAL_EQUIVALENCE_THRESHOLD:
                    # signed amplitude in units of sqrt(lifetime / branching ratio); its square is the old 'fraction'
                    unit_amplitude = sign * amplitude * np.sqrt((2*e_level.j + 1) / (2*g_level.j + 1))
                    paths.setdefault(g_level.term_symbol, []).append((g_level, k, q, unit_amplitude))

        branching_ratios = e_level.branching_ratios
        if branching_ratios is not None:
            # A listed channel with no allowed paths at its multipole order (e.g. an E3 decay) would silently vanish.
            unsupported = [f"{term_symbol} (E{orders[term_symbol]})" for term_symbol, ratio in branching_ratios.items()
                           if ratio > 0 and term_symbol in orders and term_symbol not in paths]
            if unsupported:
                raise IonSimError(f"Excited level {e_level.name} decays to {unsupported} (branching_ratios), but no paths of that "
                                  f"multipole order connect them. Only E1 and E2 decays are supported; if the order was "
                                  f"inferred incorrectly, set it with multipole_orders.")
        if branching_ratios is None:
            if len(paths) > 1:
                raise IonSimError(f"Excited level {e_level.name} has no branching ratios, but can decay to several ground "
                                  f"manifolds {sorted(paths)}. Add branching_ratios to its config entry.")
            branching_ratios = {term_symbol: 1. for term_symbol in paths}

        rates = []
        for term_symbol, manifold_paths in paths.items():
            branching_ratio = branching_ratios.get(term_symbol, 0.)
            for g_level, k, q, unit_amplitude in manifold_paths:
                if branching_ratio == 0.:
                    continue
                if e_level.energy <= g_level.energy:
                    raise IonSimError(f"Excited level {e_level.name} (energy {e_level.energy}) must be higher in energy than "
                                      f"ground level {g_level.name} (energy {g_level.energy}) to decay to it.")
                rates.append((g_level, k, q, np.sqrt(branching_ratio / lifetime) * unit_amplitude))

        if not rates and require_paths:
            raise IonSimError(f"No decay paths from excited level {e_level.name} to the given ground levels. Allowed "
                              f"ground manifolds: {sorted(paths)}; branching_ratios keys: "
                              f"{sorted(e_level.branching_ratios) if e_level.branching_ratios else None}.")
        return rates

def _decay_multipole_order(e_level: AtomicInternalEnergyLevel, g_level: AtomicInternalEnergyLevel, multipole_orders: dict[tuple[str, str], int] | None) -> int:
    """ Electric multipole order of the decay e_level -> g_level: 1 (E1) or 2 (E2).

        An entry (excited term symbol, ground term symbol) in multipole_orders takes precedence. Otherwise the order follows
            parity: E1 if it changes, E2 if not. If either parity is unknown (e.g. j1l2-coupled levels), E1 is assumed.
    """
    if multipole_orders is not None:
        if not isinstance(multipole_orders, dict):
            raise IonSimError("multipole_orders must be a dict {(excited term symbol, ground term symbol): 1 or 2}, "
                              f"got {type(multipole_orders).__name__}.")
        k = multipole_orders.get((e_level.term_symbol, g_level.term_symbol))
        if k is not None:
            if k not in (1, 2):
                raise IonSimError(f"multipole_orders values must be 1 (E1) or 2 (E2), got {k} for "
                                  f"({e_level.term_symbol!r}, {g_level.term_symbol!r}).")
            return k
    k = electric_multipole_order(g_level, e_level)
    return 1 if k is None else k


@dataclass(frozen=True, eq=False)
class Lindbladian:
    hamiltonian: Hamiltonian | None  
    dissipator: Dissipator | None 

    def __post_init__(self):
        if self.hamiltonian and self.dissipator:
            # Check if Hamiltonian and Dissipator are the same dimensionality 
            if self.hamiltonian.size != self.dissipator.size:
                raise IonSimError('Hamiltonian and Dissipator objects must have the same size (dimensionality)')
            # Check if Hamiltonian and Dissipator have the same sparse setting.  
            if self.hamiltonian.sparse != self.dissipator.sparse: 
                raise IonSimError('Input error: Both Hamiltonian and Dissipator should have the same setting for sparse variable. e.g. Set sparse = True when constructing the Hamiltonian and Dissipator objects.')
            # Check if Hamiltonian and Dissipator have the same basis
            if not (self.hamiltonian.basis).has_same_dofs(self.dissipator.basis): 
                raise IonSimError('Both Hamiltonian and Dissipator should have the same basis. Input bases contain different degrees of freedom.')

        if self.hamiltonian is None and self.dissipator is None:
            raise IonSimError('Input error: Both Hamiltonian and Dissipator inputs are None')

    @property
    def basis(self) -> StandardBasis:
        """ The basis of the Hamiltonian and the dissipator, which __post_init__ checks to be the same. """
        return (self.hamiltonian or self.dissipator).basis

    @property
    def is_time_independent(self) -> bool:
        """ True when the Hamiltonian and the dissipator are both time independent, so that L(t) = L(0) for all t. """
        return all(part.is_time_independent for part in (self.hamiltonian, self.dissipator) if part is not None)

    @property
    def size(self):
        # Lindbladian size is N^2, corresponding to an N^2 x N^2 superoperator representation
        if self.hamiltonian and self.dissipator:
            return self.hamiltonian.size**2
        elif self.hamiltonian and (self.dissipator is None):
            return self.hamiltonian.size**2
        elif self.dissipator and self.hamiltonian is None:
            return self.dissipator.size**2

    @cached_property
    def build_matrix_function(self) -> Callable:
        """ Lindbladian matrix function L(t), corresponding to an N^2 x N^2 superoperator at time t. """
        if self.hamiltonian:
            super_ham = lambda t: -1j*(
                  matrix_AYB_multiply_to_superoperator(A = self.hamiltonian.get_matrix(t), B = None) 
                - matrix_AYB_multiply_to_superoperator(A = None, B = (self.hamiltonian.get_matrix(t)).conj().T)
                )
        else:
            super_ham = lambda t: 0. 

        if self.dissipator:
            super_dissipator = self.dissipator.get_matrix
        else:
            super_dissipator = lambda t: 0. 

        # Lindbladian superoperator from hamiltonian and dissipation contributions: 
        lindbladian_function = lambda t: super_ham(t) + super_dissipator(t)
        return lindbladian_function
    
    def get_matrix(self, t):
        """ Builds the N^2 x N^2 Lindbladian matrix at time t from Kronecker products. """
        return self.build_matrix_function(t)

    def apply_to_supervector(self, supervector: Vector, t: float) -> Vector:
        """ Apply the Lindbladian at time t to a supervector i.e., by multiplying rho by H and each L_k on the left with
            right_multiply_by() (O rho) and on the right with left_multiply_by() (rho O), without forming their matrices:
                L(t) rho = -i (H(t) rho - rho H(t)^dagger) + sum_k ( L_k(t) rho L_k(t)^dagger - 1/2 { L_k(t)^dagger L_k(t), rho } )
        """
        rho = self.basis.compute_density_matrix_from_supervector(supervector)
        result = np.zeros(rho.shape, dtype=complex)
        if self.hamiltonian:
            H = self.hamiltonian
            result += -1j * (H.right_multiply_by(rho, t) - H.left_multiply_by(rho, t, adjoint=True))
        if self.dissipator:
            for L in self.dissipator.lindblad_operators:
                rho_Ldagger = L.left_multiply_by(rho, t, adjoint=True)                         # rho L^dagger
                Ldagger_L_rho = L.right_multiply_by(L.right_multiply_by(rho, t), t, adjoint=True)  # L^dagger (L rho)
                result += L.right_multiply_by(rho_Ldagger, t) - 0.5 * (Ldagger_L_rho + L.left_multiply_by(rho_Ldagger, t))
        return self.basis.compute_supervector_from_density_matrix(result)

    def evolve_supervector(self, initial_supervector: Vector, duration: float, time_evals: Vector | None = None, **kwargs):
        """ Evolve a supervector by solving the time-dependent Lindblad master equation, dy/dt = L(t) y, with L(t) applied by
            apply_to_supervector(). The N^2 x N^2 matrix is built only for zvode's Jacobian.
        """
        # solve_time_evolution_equation() assumes a Schrodinger equation form dy/dt = (-i*A)y, where i = sqrt(-1) and A <==> the function input, e.g. a Hamiltonian matrix. 
        # Therfore, we must compensate this form by multiplying by the lindbladian by i 
        assert(self.size == len(initial_supervector))
        dynamical_matrix = lambda t: self.get_matrix(t) * 1j
        dynamical_action = lambda y, t: self.apply_to_supervector(y, t) * 1j
        return solve_time_evolution_equation(dynamical_matrix, initial_supervector, duration, time_evals, apply=dynamical_action, **kwargs)
