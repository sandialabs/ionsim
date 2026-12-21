#***************************************************************************************************
# Copyright 2026 National Technology & Engineering Solutions of Sandia, LLC (NTESS).
# Under the terms of Contract DE-NA0003525 with NTESS, the U.S. Government retains certain rights
# in this software.
# Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except
# in compliance with the License. You may obtain a copy of the License at
# http://www.apache.org/licenses/LICENSE-2.0 or in the LICENSE.md file in the root IonSim directory.
#***************************************************************************************************

import numpy as np
from dataclasses import dataclass
from typing import Callable
from scipy.sparse import csr_matrix, coo_matrix
from functools import cached_property

from ionsim.basis import StandardBasis
from ionsim.operators import Operator, Coupling, EnergyShift, GeneralOperator, EnergyShiftOperator, CouplingOperator
from ionsim.custom_types import Vector, Matrix, SparseMatrix, AnyMatrix
from ionsim.ionsim_error import IonSimError
from ionsim.config import SMALLEST_ENERGY_SCALE

@dataclass(frozen=True, eq=False)
class CooEntries:
    """ The stored entries of the terms of an operator, in coordinate (COO) form. Entry k sits at (rows[k], columns[k]) and has
        strength strengths[k], oscillation rate rates[k] and term index term_indices[k]. The 0/1 matrices sum_into_rows and
        sum_into_columns add the entries into their rows and into their columns.
    """
    rows: Vector
    columns: Vector
    strengths: Vector
    rates: Vector
    term_indices: Vector
    sum_into_rows: csr_matrix
    sum_into_columns: csr_matrix

@dataclass(frozen=True, eq=False)
class MultiOperator():
    """Class for a multi-operator (composite operator) object, which represents an operator that contains multiple bare operator contributions"""
    
    basis: StandardBasis
    operators: list[Operator] 
    rotating_frame_energies: list[float]
    sparse: bool = False
    prefactor: complex = 1.

    def __post_init__(self):
        """Check that all operators belong to the same basis and have same dimensionality.""" 
        # static_matrix is built in operator.basis, so its shape is fixed by the basis size; comparing sizes avoids building it.
        size = len(self.basis.states)
        for operator in self.operators:
            if len(operator.basis.states) != size:
                raise IonSimError(f'All operators must be the same size and live in the specified basis: {type(operator).__name__} '
                                  f'has basis size {len(operator.basis.states)}, but the {type(self).__name__} basis has size {size}.')

    @property
    def size(self):
        return len(self.basis.states)

    @property
    def is_time_independent(self) -> bool:
        """ True when the operator does not depend on time. """
        return self.is_time_independent_up_to_phase and np.allclose(self.coo_entries.rates, 0., rtol=0., atol=SMALLEST_ENERGY_SCALE)

    @property
    def is_time_independent_up_to_phase(self) -> bool:
        """ True when the operator is a fixed matrix times one global phase exp(-1j rate t). """
        rates = self.coo_entries.rates
        return all(modulation is None for _, _, modulation in self.terms) and np.allclose(rates, rates[:1], rtol=0., atol=SMALLEST_ENERGY_SCALE)

    @cached_property
    def coupling_operators(self):
        """ Returns a list of all CouplingOperators in the operator list """
        coupling_ops = []
        for operator in self.operators:
            if isinstance(operator, GeneralOperator):
                if operator.couplings:
                    coupling_ops.append(operator.coupling_operator_contribution) 
            elif isinstance(operator, CouplingOperator):
                coupling_ops.append(operator)
        return coupling_ops            

    @cached_property
    def energy_shift_operators(self):
        """ Returns a list of all EnergyShiftOperators in the operator list """
        energy_shift_ops = []
        for operator in self.operators:
            if isinstance(operator, GeneralOperator):
                if operator.energy_shifts:
                    energy_shift_ops.append(operator.energy_shift_operator_contribution) 
            elif isinstance(operator, EnergyShiftOperator):
                energy_shift_ops.append(operator)
        return energy_shift_ops

    def get_matrix(self, t: float) -> AnyMatrix:
        """ Builds the (dense or sparse) matrix of the operator at time t from the stored entries of its terms on each call. """
        entries = self.coo_entries
        matrix = csr_matrix((self._evaluate_entries(t), (entries.rows, entries.columns)), shape=(self.size, self.size))
        return matrix if self.sparse else matrix.toarray()

    def _frame_shifted_coupling_matrix_and_rate_from_operator(self, operator: CouplingOperator | GeneralOperator):
        """Extracts the offdiagonal (coupling/interaction) matrix and oscillation rate matrix from an operator 
            while incorporating necessary reference frame shifts. 

            Transform operator (O) to the interaction picture by a diagonal unitary operator U representing a frame shift: 
            O' = U O U^† 

            O can be decomposed into diagonal and non-diagonal components. 
            For diagonal unitaries such as the interaction picture, the diagonal portion of O commutes: U O_diag U^† = O_diag 
            The off-diagonal (coupling) portion of O does not commute with a diagonal unitary except in the special case where all diagonal elements of U are the same.

            The off-diagonal elements of O' are |i><j| Omega_{ij} exp(-i t [omega_jj - omega_ii - omega_O,[ij] )
            where Omega_ij represents a coupling strength between state i and j, omega_aa represents the frame shift energy for state "a",
            and omega_L,[ij] is an oscillation rate for the original O operator for coupling between states i and j.  
        """
        if isinstance(operator, EnergyShiftOperator):
            raise IonSimError('Operator input should not be an EnergyShift (purely diagonal) operator.')
        if isinstance(operator, GeneralOperator):
            if operator.coupling_operator_contribution is None:   # a GeneralOperator with only diagonal elements
                return csr_matrix((self.size, self.size), dtype=complex), csr_matrix((self.size, self.size), dtype=float)

        rows, columns, strengths, rates = [], [], [], []
        for coupling in operator.couplings:   # off-diagonal elements only
            if np.abs(coupling.strength) < SMALLEST_ENERGY_SCALE:
                continue
            try:
                row, column = self.basis.state_indices[coupling.row_state], self.basis.state_indices[coupling.column_state]
            except KeyError as exc:
                msg = []
                if coupling.row_state not in self.basis.state_indices:
                    msg.append(f"{coupling.row_state=}")
                if coupling.column_state not in self.basis.state_indices:
                    msg.append(f"{coupling.column_state=}")
                msg = ", ".join(msg)
                raise IonSimError(f"A coupling of {type(operator).__name__} has {msg} not in the basis {self.basis}"
                                  f" type={type(self).__name__}.") from exc

            total_rate = coupling.oscillation_rate + self.rotating_frame_energies[row] - self.rotating_frame_energies[column]
            ### [row, column] corresponds to phase factor next to raising operator: sigma^dagger exp[-i rate t]
            rows.append(row)
            columns.append(column)
            strengths.append(coupling.strength)
            rates.append(total_rate if abs(total_rate) > SMALLEST_ENERGY_SCALE else 0.)
        shape = (self.size, self.size)
        coupling_matrix = csr_matrix((np.array(strengths, dtype=complex), (rows, columns)), shape=shape)
        rate_matrix = csr_matrix((np.array(rates, dtype=float), (rows, columns)), shape=shape)
        return coupling_matrix, rate_matrix 

    # ---- Evaluation of the operator sum as stored ----
    @cached_property
    def terms(self) -> list[tuple]:
        """ Builds the operator as a sum of terms sum_k f_k(t) matrix_k o exp(-1j rate_k t), as a list of (matrix_k, rate_k, f_k), with
            sparse matrices, rate_k None for an energy shift, and f_k None when unmodulated.

            Every operator is used as stored, (with no Hermitian conjugate added; pass C and adjoint(C) directly to construct Hermitian operator). 
                energy shifts: static diagonal * f(t).
                couplings: C * exp(-1j rate t) * f(t).
        """
        terms = []
        for operator in self.operators:
            parts = [operator]
            if isinstance(operator, GeneralOperator):
                parts = [part for part in (operator.energy_shift_operator_contribution if operator.energy_shifts else None,
                                           operator.coupling_operator_contribution if operator.couplings else None) if part is not None]
            for part in parts:
                if isinstance(part, EnergyShiftOperator):
                    terms.append((csr_matrix(part.static_matrix, dtype=complex), None, part.modulation_function))
                elif isinstance(part, CouplingOperator):
                    matrix, rate = self._frame_shifted_coupling_matrix_and_rate_from_operator(part)
                    terms.append((csr_matrix(matrix, dtype=complex), csr_matrix(rate), part.modulation_function))
                else:
                    raise IonSimError(f"Unsupported operator type {type(part).__name__} in {type(self).__name__}.")
        return terms

    @cached_property
    def coo_entries(self) -> CooEntries:
        """ The stored entries of the terms, as CooEntries. """
        # The empty first entry fixes the types, and leaves an operator with no terms as the zero operator.
        entries = [(np.zeros(0, dtype=int), np.zeros(0, dtype=int), np.zeros(0, dtype=complex), np.zeros(0), np.zeros(0, dtype=int))]
        for k, (matrix, rate, _) in enumerate(self.terms):
            coo = coo_matrix(matrix)
            rates = np.zeros(coo.nnz) if rate is None else np.asarray(rate[coo.row, coo.col]).ravel()
            entries.append((coo.row, coo.col, coo.data, rates, np.full(coo.nnz, k)))
        rows, columns, strengths, rates, term_indices = [np.concatenate(column) for column in zip(*entries)]

        def scatter(targets: np.ndarray) -> csr_matrix:
            """ The 0/1 matrix of shape (size, number of entries) that adds entry k into targets[k]. """
            return csr_matrix((np.ones(len(targets)), (targets, np.arange(len(targets)))), shape=(self.size, len(targets)))
        return CooEntries(rows, columns, strengths, rates, term_indices, scatter(rows), scatter(columns))

    def stored_entries(self) -> list[tuple[int, int, complex, float, Callable | None]]:
        """ The stored entries as a list of (row, column, strength, rate, modulation_function), 
            The entries sum to the operator: get_matrix(t) = sum of strength * f(t) * exp(-1j rate t) |row><column| 
                strength includes the prefactor (unlike coo_entries.strengths); entries with zero strength are left out,
                rate is in the operator's frame, a position (row, column) can appear in more than one entry, 
                a Hamiltonian's entries include H0 and the Hermitian conjugates of its couplings. """
        entries = self.coo_entries
        modulation_functions = [modulation_function for _, _, modulation_function in self.terms]
        return [(int(row), int(column), complex(self.prefactor * strength), float(rate), modulation_functions[term])
                for row, column, strength, rate, term
                in zip(entries.rows, entries.columns, entries.strengths, entries.rates, entries.term_indices) if strength != 0]

    def _evaluate_entries(self, t: float) -> Vector:
        """ The values of the stored entries at time t: prefactor * strength * exp(-1j rate t) * f(t), with f the modulation of the term. """
        entries = self.coo_entries
        coefficients = np.array([1. if f is None else f(t) for _, _, f in self.terms])
        return self.prefactor * entries.strengths * np.exp(-1j * entries.rates * t) * coefficients[entries.term_indices]

    def right_multiply_by(self, X: Vector | Matrix, t: float, adjoint: bool = False) -> Vector | Matrix:
        """ O(t) X, or O(t)^dagger X if adjoint: the operator right-multiplied by X. Computed through the stored entries of the
            terms, without forming the matrix, for X a vector or a matrix whose first axis is the basis index. Each entry (i, j, value) of O adds value * X[j] to row i of O X (for O^dagger X,
            conj(value) * X[i] to row j).
        """
        entries = self.coo_entries
        values = self._evaluate_entries(t)
        # X[idx] picks rows of X (or elements of a vector); the transposes let each value scale a whole row of X.
        if adjoint:
            return entries.sum_into_columns @ (values.conj() * X[entries.rows].T).T
        return entries.sum_into_rows @ (values * X[entries.columns].T).T

    def left_multiply_by(self, X: Vector | Matrix, t: float, adjoint: bool = False) -> Vector | Matrix:
        """ X O(t), or X O(t)^dagger if adjoint: the operator left-multiplied by X. Computed through the stored entries of the
            terms, without forming the matrix, for X a vector (treated as a row vector) or a matrix whose last axis is the basis
            index. Each entry (i, j, value) of O adds value * X[:, i] to
            column j of X O (for X O^dagger, conj(value) * X[:, j] to column i).
        """
        entries = self.coo_entries
        values = self._evaluate_entries(t)
        # X[..., idx] picks columns of X (or elements of a vector); the transposes let the scatter matrices sum them into columns.
        if adjoint:
            return (entries.sum_into_rows @ (values.conj() * X[..., entries.columns]).T).T
        return (entries.sum_into_columns @ (values * X[..., entries.rows]).T).T


def to_MultiOperator(input_operator: Operator, rotating_frame_energies: list[float] | None=None, sparse: bool=False):
    """ Converts an Operator object to a MultiOperator object """ 
    _rotating_frame_energies = rotating_frame_energies if rotating_frame_energies else [0.]*len(input_operator.basis.states) 
    return MultiOperator(input_operator.basis, [input_operator], _rotating_frame_energies, sparse)
