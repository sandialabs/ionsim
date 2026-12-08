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
from functools import cached_property
from icecream import ic

from ionsim.basis import StandardBasis
from ionsim.operators import Operator, Coupling, EnergyShift, GeneralOperator, EnergyShiftOperator, CouplingOperator
from ionsim.custom_types import Vector, Matrix, SparseMatrix, AnyMatrix
from ionsim.config import NUMERICAL_EQUIVALENCE_THRESHOLD, SMALLEST_ENERGY_SCALE
from ionsim.custom_math import solve_time_evolution_equation
from ionsim.multi_operator import MultiOperator
from ionsim.ionsim_error import IonSimError

@dataclass(frozen=True, eq=False)
class Hamiltonian(MultiOperator):
    """ Hamiltonian H(t) = H0 + sum_k O_k(t) in the rotating frame rotating_frame_energies (H0: the basis state energies
        shifted by the frame).

        Hermitian conjugates are added automatically: each coupling operator is read as one half of a Hermitian term. Of each
        (i, j), (j, i) pair of its stored couplings only one is kept. 
        So pass a CouplingOperator C (or a Hermitian matrix stored with one rate) once:
            - passing C and adjoint(C) separately doubles the term, as does passing hermitian_contributions(C);
            - adjoint(C) alone gives the same Hamiltonian as C.
    """

    def __post_init__(self):
        super().__post_init__()

    @property
    def energies(self):
        return [state.energy + energy for state, energy in zip(self.basis.states, self.rotating_frame_energies)]

    @property
    def coupling_modulation_functions(self):
        return [operator.modulation_function for operator in self.coupling_operators]

    @property
    def energy_shift_modulation_functions(self):
        return [operator.modulation_function for operator in self.energy_shift_operators]

    @cached_property
    def H0_H0Shifts_Hints_and_rates(self):
        """
            Function to compute contributions to the Hamiltonian from the user-specified operators list. 
            Returns: 
                - The non-interacting Hamiltonian (H0), 
                - energy shift Hamiltonians (H0_shifts) and, 
                - the interacting Hamiltonian (Hint) for each coupling operator 
                - Hint's corresponding oscillation rate matrix.
            In the constructor, GeneralOperators are decomposed into EnergyShiftOperator (diagonal) 
                and CouplingOperator (off-diagonal) contributions.
        """
        # H0 is bare Hamiltonian that accounts for interaction frame shifts 
        H0 = csr_matrix(np.diag([energy if abs(energy) > SMALLEST_ENERGY_SCALE else 0 for energy in self.energies]))
        H0_shifts = []  
        Hints = []
        rates = []

        # Extract all hamiltonian contributions from each operator 
        # Coupling operators:  
        for operator in self.coupling_operators:
            # Extract offdiagonal elements --> Hint and Oscillation rate 
            # Build Hint, rate_matrix from half matrices since the operators are Hermitian and will be treated as such in subsequent functions  
            unique_couplings = operator._unique_couplings_from_hermitian_coupling_matrix(operator.basis, operator.static_matrix, operator.rate_matrix) 
            Hint, rate_matrix = self._frame_shifted_coupling_matrix_and_rate_from_operator(CouplingOperator(operator.basis, unique_couplings, operator.modulation_function))
            Hints.append(Hint)
            rates.append(rate_matrix)

        # Energy shift operators:  
        for operator in self.energy_shift_operators:
            H0_shifts.append(operator.static_matrix) 

        return H0, H0_shifts, Hints, rates 

    @cached_property
    def terms(self) -> list[tuple]:
        """ H(t) = H0 + sum_k f_k(t) H0_shift_k + Hint(t) + Hint(t)^dagger, with Hint(t) = sum_k g_k(t) Hint_k o exp(-1j rate_k t)
            (o: elementwise product), as a list of terms (matrix, rate, modulation), from which get_matrix(),
            right_multiply_by() and left_multiply_by() are all built. Hint_k^dagger has rate -rate_k^T and modulation conj(g_k).
        """
        sparse_H0, sparse_H0_shifts, sparse_Hints, sparse_rates = self.H0_H0Shifts_Hints_and_rates
        energy_shifts = [(H_shift, None, f) for H_shift, f in zip(sparse_H0_shifts, self.energy_shift_modulation_functions)]
        couplings = list(zip(sparse_Hints, sparse_rates, self.coupling_modulation_functions))
        conjugate = lambda g: None if g is None else (lambda t: np.conj(g(t)))
        coupling_adjoints = [(Hint.conj().T, -rate.T, conjugate(g)) for Hint, rate, g in couplings]
        return [(sparse_H0, None, None)] + energy_shifts + couplings + coupling_adjoints

    def evolve_wavefunction(self, initial_wavefunction: Vector, duration: float, time_evals: Vector | None = None, **kwargs):
        """Evolve a wavefunction by solving the time-dependent Schrodinger equation, with H(t) psi computed by right_multiply_by()."""
        assert(self.size == len(initial_wavefunction))
        import time
        from icecream import ic
        start = time.perf_counter()
        result = solve_time_evolution_equation(self.get_matrix, initial_wavefunction, duration, time_evals, apply=self.right_multiply_by, **kwargs)
        end = time.perf_counter()
        ic(f'Evolving wavefunction took {end-start} seconds.')
        return result

    def adiabatically_eliminate(self, levels_to_eliminate: list, dissipator=None, **kwargs):
        """ Adiabatically eliminate levels (e.g. far-detuned intermediate levels of a multi-photon transition).

            Returns an AdiabaticEliminationResult with the effective Hamiltonian (and Dissipator, if one is given) on the
            reduced product basis. See ionsim.adiabatic_eliminator.adiabatically_eliminate for the arguments and method.
        """
        from ionsim.adiabatic_eliminator import adiabatically_eliminate
        return adiabatically_eliminate(self, levels_to_eliminate, dissipator, **kwargs)
