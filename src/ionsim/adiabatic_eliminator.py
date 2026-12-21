#***************************************************************************************************
# Copyright 2026 National Technology & Engineering Solutions of Sandia, LLC (NTESS).
# Under the terms of Contract DE-NA0003525 with NTESS, the U.S. Government retains certain rights
# in this software.
# Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except
# in compliance with the License. You may obtain a copy of the License at
# http://www.apache.org/licenses/LICENSE-2.0 or in the LICENSE.md file in the root IonSim directory.
#***************************************************************************************************

from __future__ import annotations

import warnings
from dataclasses import replace

import numpy as np

from ionsim.basis import StandardBasis
from ionsim.degree_of_freedom import AtomicStructure
from ionsim.energy_level import EnergyEigenstate, EnergyLevel
from ionsim.operators import Coupling, CouplingOperator, EnergyShift, EnergyShiftOperator, Operator
from ionsim.multi_operator import MultiOperator
from ionsim.hamiltonian import Hamiltonian
from ionsim.lindbladian import Dissipator, Lindbladian
from ionsim.ionsim_error import IonSimError
from ionsim.config import SMALLEST_ENERGY_SCALE, RELATIVE_FREQUENCY_RESOLUTION
from ionsim.custom_types import Vector, Matrix


class AdiabaticEliminator:
    """ Adiabatic elimination of far-detuned levels from a Hamiltonian (and optionally a Dissipator), at second order in the
        couplings to them, for continuous-wave drives. The elimination runs on construction:
            effective_model = AdiabaticEliminator(full_hamiltonian, levels_to_eliminate, full_dissipator)
            Lindbladian(effective_model.effective_hamiltonian, effective_model.effective_dissipator).evolve_supervector(...)

        Method: Reiter and Sorensen, PRA 85, 032111 (2012), with one resolvent per drive frequency. The basis is split into
        kept states p and eliminated states q. A coupling <q|H|p> = v_k e^{-i w_k t}, with w_k its rate in the frame, has the
        complex denominator
            D_k(p, q) = E_p - E_q + w_k + i Gamma_q / 2,
        with E_j the frame-shifted energy of state j and Gamma_q = (sum_L L^dagger L)_qq. A Lindblad element
        lambda_gq e^{-i r_gq t} |g><q| is the decay q -> g. Then
            H_eff(p, p') = H(p, p') + 1/2 sum_q sum_{k, l} conj(v_l) v_k [1/D_k(p', q) + 1/conj(D_l(p, q))] e^{-i (w_k - w_l) t}
            L_eff(g, p)  = L(g, p) + sum_q sum_k lambda_gq v_k / D_k(p, q) e^{-i (r_gq + w_k) t}
        with l running over the couplings from p and k over those from p'. H_eff holds the light shifts and the two-photon
        couplings, L_eff Rayleigh (g = p) and Raman (g != p) scattering; the terms among kept states, H(p, p') and L(g, p),
        are unchanged.

        Approximations, each reported in a property and compared with validity_threshold:
            - the expansion parameter |v / D| (max_perturbation_ratio);
            - diagonal terms a e^{-iwt} + c.c. oscillating at a beat rate w may be replaced by zero (their time average), which
              neglects phase excursions epsilon = 2|a| / w (averaged_out_shifts, modulated_shifts);
            - scattering amplitudes are grouped by the frequency of the emitted photon, which does not depend on the
              frame, and added coherently within a group; groups at different frequencies are separate Lindblad operators
              (the secular approximation, max_secular_ratio).
        Counter-rotating drive terms add Bloch-Siegert corrections to the light shifts and couplings; the scattering paths
        they excite would emit at negative frequency and are dropped (dropped_counter_rotating_scattering_rates).
    """

    def __init__(self, full_hamiltonian: Hamiltonian, levels_to_eliminate: list[EnergyLevel], full_dissipator: Dissipator | None = None,
                 *, validity_threshold: float = 0.1, time_average_oscillating_shifts: bool | None = None, rwa_rate_cutoff: float | None = None):
        """ - full_hamiltonian: Hamiltonian on a StandardBasis.
            - levels_to_eliminate: levels to eliminate, matched by name in every AtomicStructure DOF (so the same levels of
                identical atoms are eliminated too). Every basis state containing one of them is eliminated.
            - full_dissipator: optional Dissipator on the same basis and frame as the Hamiltonian. Its elements out of
                eliminated states must be decays into lower-lying kept states; any other element on an eliminated state
                (decay among or into eliminated states, their dephasing, or excitation out of them) raises.
            - validity_threshold: largest accepted value of the small parameters of the approximations (class docstring).
            - time_average_oscillating_shifts: None (default) time-averages an oscillating diagonal term only if
                epsilon <= validity_threshold and keeps it as a modulated energy shift otherwise; True averages all of them
                (warning for epsilon > validity_threshold); False keeps all of them, except those faster than rwa_rate_cutoff.
            - rwa_rate_cutoff: if given (rad/s), drop effective couplings faster than this, e.g. cross terms of two Raman
                beams near twice the qubit frequency, which make the effective model stiff (see dropped_fast_couplings);
                oscillating diagonal terms faster than this are always time-averaged (averaged_out_shifts).
        """
        for name, value, expected in (('full_hamiltonian', full_hamiltonian, Hamiltonian), ('full_dissipator', full_dissipator, Dissipator)):
            if not (isinstance(value, expected) or (name == 'full_dissipator' and value is None)):
                hint = (f"; pass lindbladian.{name.removeprefix('full_')} for a Lindbladian" if isinstance(value, Lindbladian)
                        else "")
                raise IonSimError(f"{name} must be a {expected.__name__}, got {type(value).__name__}{hint}.")
        if not (time_average_oscillating_shifts is None or isinstance(time_average_oscillating_shifts, (bool, np.bool_))):
            raise IonSimError(f"time_average_oscillating_shifts must be None, True or False, got {time_average_oscillating_shifts!r}.")
        if not isinstance(full_hamiltonian.basis, StandardBasis):
            raise IonSimError("Adiabatic elimination requires a Hamiltonian on a StandardBasis of energy eigenstates.")
        if full_dissipator is not None:
            basis, dissipator_basis = full_hamiltonian.basis, full_dissipator.basis
            if dissipator_basis is not basis and (len(dissipator_basis.states) != len(basis.states) or
                                                  any(a is not b for a, b in zip(dissipator_basis.states, basis.states))):
                raise IonSimError("The dissipator must be built on the same basis as the Hamiltonian.")
            if not np.allclose(full_dissipator.rotating_frame_energies, full_hamiltonian.rotating_frame_energies, rtol=0.,
                               atol=SMALLEST_ENERGY_SCALE):
                raise IonSimError("The dissipator and the Hamiltonian must use the same rotating_frame_energies.")

        # 1. Parse inputs
        self._full_hamiltonian = full_hamiltonian
        self._full_dissipator = full_dissipator
        self._validity_threshold = validity_threshold
        self._time_average_oscillating_shifts = None if time_average_oscillating_shifts is None else bool(time_average_oscillating_shifts)
        self._rwa_rate_cutoff = rwa_rate_cutoff

        # 2. Split the basis into kept states P (in reduced-basis order) and eliminated states Q, and build the reduced basis
        self._P, self._Q, self._reduced_basis = self._partition_basis(full_hamiltonian.basis, list(levels_to_eliminate))
        self._full_to_reduced_basis_index_map = {p: a for a, p in enumerate(self._P)}

        # 3. Determine frequency resolution based on model's frequency scales: rates closer than it are treated as equal
        self._frequency_resolution = self._compute_frequency_resolution(full_hamiltonian, full_dissipator)

        # 4. Read the Hamiltonian: energies, operators among kept states, and couplings to eliminated states
        energies, unchanged_operators, couplings_to_Q = self._read_hamiltonian(full_hamiltonian)

        # 5. Read the dissipator: decay rates of eliminated states, scattering channels, and decay among kept states
        gammas, lindblad_channels, unchanged_lindblad = self._read_dissipator(full_dissipator)

        # 6. Compute denominators D = E_p + w - E_q + i Gamma_q / 2 of the (second-order) couplings to eliminated states, and the expansion parameter
        couplings_with_denominators, self._max_perturbation_ratio = self._compute_denominators(couplings_to_Q, energies, gammas)

        # 7. Build effective Hamiltonian: terms among kept states plus the second-order terms
        (self._effective_hamiltonian, self._light_shift_operator, self._averaged_out_shifts, self._modulated_shifts,
         self._dropped_fast_couplings) = self._build_effective_hamiltonian(full_hamiltonian, unchanged_operators, couplings_with_denominators)

        # 8. Build effective dissipator: scattering through eliminated states plus decay among kept states
        (self._effective_dissipator, self._scattering_matrices_by_frequency, self._dropped_counter_rotating_scattering_rates,
         self._max_secular_ratio) = self._build_effective_dissipator(full_dissipator, lindblad_channels, 
                                                                    unchanged_lindblad, couplings_with_denominators)
        # 9. Build effective Lindbladian 
        self._effective_lindbladian = Lindbladian(self._effective_hamiltonian, self._effective_dissipator)


    ### Full model and frequency resolution
    @property
    def full_hamiltonian(self) -> Hamiltonian:
        """ The full Hamiltonian. """
        return self._full_hamiltonian

    @property
    def full_dissipator(self) -> Dissipator | None:
        """ The full Dissipator, or None. """
        return self._full_dissipator

    @property
    def frequency_resolution(self) -> float:
        """ Frequency resolution (rad/s): frequencies (rates) below this are treated as equal, which absorbs the
            floating-point error of rates built from optical-scale frequencies. It is config.RELATIVE_FREQUENCY_RESOLUTION
            times the largest frequency of the problem. """
        return self._frequency_resolution

    ### Results 
    @property
    def effective_hamiltonian(self) -> Hamiltonian:
        """ Effective Hamiltonian on reduced_basis, in the original frame restricted to the kept states. """
        return self._effective_hamiltonian

    @property
    def effective_dissipator(self) -> Dissipator | None:
        """ Effective Dissipator on reduced_basis (scattering plus any decay among kept states), or None without a
            dissipator input. """
        return self._effective_dissipator

    @property
    def effective_lindbladian(self) -> Lindbladian:
        """ Lindbladian(effective_hamiltonian, effective_dissipator): generator for the effective master equation on reduced_basis. """
        return self._effective_lindbladian

    @property
    def reduced_basis(self) -> StandardBasis:
        """ Product basis without the eliminated levels. """
        return self._reduced_basis

    @property
    def kept_states(self) -> list[EnergyEigenstate]:
        """ Kept states of the full basis; kept_states[i] corresponds to reduced_basis.states[i]. """
        return [self._full_hamiltonian.basis.states[i] for i in self._P]

    @property
    def eliminated_states(self) -> list[EnergyEigenstate]:
        """ Eliminated states of the full basis. """
        return [self._full_hamiltonian.basis.states[i] for i in self._Q]

    @property
    def light_shifts(self) -> EnergyShiftOperator:
        """ Static light shifts (rad/s) from the elimination, as an unmodulated EnergyShiftOperator on the reduced_basis that
            effective_hamiltonian contains (no elements if there are none): the real part of the second-order diagonal terms at zero rate, 
            Shifts below config.SMALLEST_ENERGY_SCALE are omitted. 

            Not included: the input's own energy shifts, averaged_out_shifts (zero on average) and modulated_shifts (their
            own operators); the imaginary part, the loss, is the scattering in effective_dissipator. 
        """
        return self._light_shift_operator

    @property
    def max_perturbation_ratio(self) -> float:
        """ max |v / D| over the couplings to eliminated states. """
        return self._max_perturbation_ratio

    @property
    def averaged_out_shifts(self) -> list[dict]:
        """ Oscillating diagonal terms a e^{-iwt} + c.c. removed because their oscillations are fast with respect to 
            their own amplitude: 2 |a| / rate << 1.

            Returns a list of dicts with 'state', 'amplitude' (rad/s), 'rate' (w, rad/s, in the frame) and 'epsilon' (2|a| / rate). 
        """
        return [dict(term) for term in self._averaged_out_shifts]

    @property
    def modulated_shifts(self) -> list[dict]:
        """ Oscillating diagonal terms a e^{-iwt} + c.c. kept in effective_hamiltonian as modulated energy shifts with amplitude |a|
            2|a| cos(w t - arg a); dicts with the keys of averaged_out_shifts. """
        return [dict(term) for term in self._modulated_shifts]

    @property
    def max_secular_ratio(self) -> float:
        """ max ||L_i|| ||L_j|| / |nu_i - nu_j| over the photon-frequency groups of each input Lindblad operator (0 without
            a dissipator). """
        return self._max_secular_ratio

    @property
    def dropped_fast_couplings(self) -> list[dict]:
        """ Couplings dropped from the effective Hamiltonian because |rate| > rwa_rate_cutoff. 
            Each item is a dict with keys 'row_state', 'column_state' (reduced states, row_state first in reduced_basis), 
                'amplitude' (rad/s) and 'frame_shifted_rate'. Each coupling's Hermitian conjugate was dropped too and is not listed. 
        """
        return [dict(term) for term in self._dropped_fast_couplings]

    @property
    def dropped_counter_rotating_scattering_rates(self) -> Vector:
        """ Scattering rate (1/s) out of each reduced state through the dropped paths excited by counter-rotating drive
            terms (read-only array), to compare with scattering_rate_of_state; zero without counter-rotating terms. """
        return self._dropped_counter_rotating_scattering_rates

    @property
    def scattering_matrices_by_frequency(self) -> list[tuple[Matrix, float]]:
        """ (matrix, nu) pairs: the scattering part of the effective jump operators as a Matrix on the reduced basis (no decay),  
              where entry [g, p] is the amplitude from kept state p to g, with the photon frequency nu [rad/s] of its group. 
            One pair per photon frequency of each input Lindblad operator, so nu can repeat. """
        return list(self._scattering_matrices_by_frequency)

    # ---- Scattering and light-shift queries ----
    # Each accepts a kept state as a state of reduced_basis, the same state of the full basis (an element of
    # kept_states), or its index in reduced_basis.
    def _index_of_state(self, state: EnergyEigenstate | int) -> int:
        """ Index in reduced_basis of a reduced-basis state, a kept state of the full basis, or an index. """
        n_kept, basis = len(self._P), self._full_hamiltonian.basis
        if isinstance(state, (int, np.integer)):
            if not 0 <= state < n_kept:
                raise IonSimError(f"State index {state} is out of range for the reduced basis of {n_kept} states.")
            return int(state)
        for index, reduced_state in enumerate(self._reduced_basis.states):
            if reduced_state is state:
                return index
        for index, full_index in enumerate(self._P):  # kept_states[i] is reduced_basis.states[i]
            if basis.states[full_index] is state:
                return index
        if any(basis.states[q] is state for q in self._Q):
            raise IonSimError(f"State {state.name} is eliminated.")
        raise IonSimError(f"State {getattr(state, 'name', state)} is not a state of the reduced or the full basis.")

    def light_shift_of_state(self, state: EnergyEigenstate | int) -> float:
        """ Light shift (rad/s) of a kept state; see light_shifts. """
        return float(np.real(self._light_shift_operator.static_vector[self._index_of_state(state)]))

    def differential_light_shift_between_states(self, state_1: EnergyEigenstate | int, state_2: EnergyEigenstate | int) -> float:
        """ light_shift_of_state(state_1) - light_shift_of_state(state_2) (rad/s): the shift of the transition frequency
            E_1 - E_2 by the elimination. Energy shifts of the input Hamiltonian and oscillating shifts are not included. """
        return self.light_shift_of_state(state_1) - self.light_shift_of_state(state_2)

    def scattering_rate_of_state(self, state: EnergyEigenstate | int) -> float:
        """ Total photon-scattering rate (1/s) of a kept state p, sum_L sum_g |L_eff(g, p)|^2. """
        p = self._index_of_state(state)
        return float(sum(np.sum(np.abs(matrix[:, p])**2) for matrix, _ in self._scattering_matrices_by_frequency))

    def rayleigh_scattering_rate_of_state(self, state: EnergyEigenstate | int) -> float:
        """ Elastic (Rayleigh) scattering rate (1/s) of a kept state p, sum_L |L_eff(p, p)|^2. """
        p = self._index_of_state(state)
        return float(sum(np.abs(matrix[p, p])**2 for matrix, _ in self._scattering_matrices_by_frequency))

    def raman_scattering_rate_of_state(self, state: EnergyEigenstate | int, final_state: EnergyEigenstate | int | None = None) -> float:
        """ Inelastic (Raman) scattering rate (1/s) of a kept state, to final_state or to all other states. """
        p = self._index_of_state(state)
        if final_state is None:
            return self.scattering_rate_of_state(p) - self.rayleigh_scattering_rate_of_state(p)
        g = self._index_of_state(final_state)
        if g == p:
            raise IonSimError("The final state of Raman scattering must differ from the initial state.")
        return float(sum(np.abs(matrix[g, p])**2 for matrix, _ in self._scattering_matrices_by_frequency))

    def elastic_dephasing_rate_between_states(self, state_a: EnergyEigenstate | int, state_b: EnergyEigenstate | int) -> float:
        """ Decay rate (1/s) of the coherence between two kept states a and b by elastic scattering alone,
            1/2 sum_L |L_eff(a, a) - L_eff(b, b)|^2: only scattering that distinguishes the states dephases them. """
        a, b = self._index_of_state(state_a), self._index_of_state(state_b)
        return float(0.5 * sum(np.abs(matrix[a, a] - matrix[b, b])**2 for matrix, _ in self._scattering_matrices_by_frequency))

    # Steps of the elimination, called in order by __init__ 
    def _partition_basis(self, basis: StandardBasis, levels_to_eliminate: list[EnergyLevel]) -> tuple[list[int], list[int], StandardBasis]:
        """ Split the basis into kept and eliminated states and build the reduced basis. Levels are matched by name in
            every AtomicStructure DOF; kept states are matched to the reduced basis by their components. Returns (full-basis
            indices of the kept states in reduced-basis order, full-basis indices of the eliminated states, reduced basis). """
        # Check levels are consistent with basis and none are missing 
        if not levels_to_eliminate:
            raise IonSimError("Specify at least one level to eliminate.")
        names = {level.name for level in levels_to_eliminate}
        eliminated_levels = [level for dof in basis.degrees_of_freedom if isinstance(dof, AtomicStructure)
                             for level in dof.energy_levels if level.name in names]
        missing = sorted(names - {level.name for level in eliminated_levels})
        if missing:
            raise IonSimError(f"Levels {missing} are not in any AtomicStructure degree of freedom of the basis.")

        # Gather states that will be kept (P) vs. eliminated (Q) 
        eliminated_ids = {id(level) for level in eliminated_levels}
        # Q: list of indices of eliminated states in the full basis 
        Q = [i for i, state in enumerate(basis.states) if any(id(c) in eliminated_ids for c in state.components)]
        # kept is list of kept states in the full basis 
        kept = [i for i in range(len(basis.states)) if i not in set(Q)]
        if not kept:
            raise IonSimError("Eliminating these levels leaves no states in the reduced basis.")

        # Build reduced subspace on P 
        reduced_basis = basis.build_subspace_basis_from_levels_to_project(eliminated_levels)
        if len(reduced_basis.states) != len(kept):
            raise IonSimError("The reduced basis must be the product basis of the kept levels; eliminating these levels does "
                              "not leave a product basis.")
        # Build lookup table for states in the reduced basis by memory  
        lookup = {tuple(id(c) for c in state.components): index for index, state in enumerate(reduced_basis.states)}
        reduced_index = {}
        for i in kept:
            key = tuple(id(c) for c in basis.states[i].components)
            if key not in lookup:
                raise IonSimError(f"Kept state {basis.states[i].name} is not in the reduced basis.")
            reduced_index[i] = lookup[key]
        # Return indices of kept states in the full basis, indices of eliminated states, and reduced basis: 
        return sorted(kept, key=lambda i: reduced_index[i]), Q, reduced_basis

    def _compute_frequency_resolution(self, hamiltonian: Hamiltonian, dissipator: Dissipator | None) -> float:
        """ See frequency_resolution; the largest frequency from the state, frame energies, and the rates of the
                entries of the Hamiltonian and the Lindblad operators. """
        scales = [np.max(np.abs([state.energy for state in hamiltonian.basis.states])),
                  np.max(np.abs(hamiltonian.rotating_frame_energies)),
                  np.max(np.abs(hamiltonian.coo_entries.rates), initial=0.)]
        if dissipator is not None:
            scales += [np.max(np.abs(operator.coo_entries.rates), initial=0.) for operator in dissipator.lindblad_operators]
        return RELATIVE_FREQUENCY_RESOLUTION * max(max(scales), SMALLEST_ENERGY_SCALE)

    def _read_hamiltonian(self, hamiltonian: Hamiltonian) -> tuple[np.ndarray, list[Operator], dict]:
        """ Read the Hamiltonian. Returns
                energies: static diagonal (frame-shifted energies plus static shifts) of the full basis,
                unchanged_operators: the input's coupling and energy-shift operators restricted to the kept states, in the
                    reduced basis, with their elements and modulation functions as given; the elimination leaves them
                    unchanged,
                couplings_to_Q: q -> list of (p, v, w), the couplings <q|H|p> = v e^{-iwt} from kept states p to eliminated
                    states q (notation of the class docstring), read from the stored entries, strength mod_function(t)
                    e^{-i rate t} |row><column|, which include the Hermitian conjugates. """
        basis, reduced_states = hamiltonian.basis, self._reduced_basis.states
        Q_set = set(self._Q)
        static_diagonal = np.zeros(len(basis.states), dtype=complex)
        couplings_to_Q = {q: [] for q in self._Q}
        for row, column, strength, rate, mod_function in hamiltonian.stored_entries():
            if row == column:
                if abs(rate) > SMALLEST_ENERGY_SCALE:
                    raise IonSimError(f"Diagonal Hamiltonian entry of {basis.states[row].name} oscillates at rate {rate}; "
                                      f"expected a static or modulated energy shift.")
                if mod_function is None:
                    static_diagonal[row] += strength
                elif row in Q_set:
                    raise NotImplementedError("Modulated energy shifts of eliminated states are not supported (CW only).")
            elif row in Q_set and column in Q_set:
                raise NotImplementedError(f"Couplings among eliminated states ({basis.states[row].name} <-> "
                                          f"{basis.states[column].name}) are not supported; this needs the resolvent of "
                                          f"the eliminated block.")
            elif row in Q_set or column in Q_set:
                if mod_function is not None:
                    raise NotImplementedError("Modulated couplings to eliminated states are not supported (CW drives only).")
                if row in Q_set:  # <q|H|p> = v e^{-iwt} with q = row, p = column; the entry <p|H|q> is its Hermitian conjugate
                    couplings_to_Q[row].append((column, strength, rate))

        # Elements between kept states, moved to the reduced basis. The Hamiltonian built from them adds the Hermitian
        # conjugates of the couplings as the input Hamiltonian does; oscillation rates are bare, so the frame does not enter.

        # Table that maps state in full basis to state in reduced basis 
        reduced_state_of = {basis.states[p]: reduced_states[a] for p, a in self._full_to_reduced_basis_index_map.items()}

        # Get the operators unchanged by the elimination procedure 
        unchanged_operators = []
        for operator in hamiltonian.coupling_operators + hamiltonian.energy_shift_operators:
            elements = [replace(element, row_state=reduced_state_of[element.row_state],
                                column_state=reduced_state_of[element.column_state],
                                strength=hamiltonian.prefactor * element.strength)
                        for element in operator.elements
                        if element.row_state in reduced_state_of and element.column_state in reduced_state_of]
            if elements:
                unchanged_operators.append(replace(operator, basis=self._reduced_basis, elements=elements))
        return np.real(static_diagonal), unchanged_operators, couplings_to_Q

    def _read_dissipator(self, dissipator: Dissipator | None) -> tuple[Vector, list, list]:
        """ Sort the dissipator's stored entries. For decay, each Lindblad: L = decay_amplitude e^{-i rate t} |g><e| 
                gammas: decay rate of each full-basis state, diag(sum_L L^dagger L),
                lindblad_channels: per Lindblad operator, list of (g, q, decay_amplitude, rate) for decays of eliminated
                    states q into kept states g,
                unchanged_lindblad: per Lindblad operator, list of (g, e, decay_amplitude, rate) for the elements among kept
                    states g and e, which the elimination leaves unchanged;
            all empty without a dissipator. """
        Q = self._Q
        P_set, Q_set = set(self._P), set(Q)
        gammas = np.zeros(len(self._P) + len(Q))
        lindblad_channels, unchanged_lindblad = [], []
        if dissipator is None:
            return gammas, lindblad_channels, unchanged_lindblad
        basis = dissipator.basis

        decay_of_Q = np.zeros((len(Q), len(Q)), dtype=complex)  # sum_L L^dagger L on the eliminated block
        # Find which Lindblad operators are in the P subspace vs. coupling P and Q spaces 
        for operator in dissipator.lindblad_operators:
            channel, unchanged = [], []
            for g, e, decay_amplitude, rate, mod_function in operator.stored_entries():
                if mod_function is not None:
                    raise NotImplementedError("Modulated Lindblad operators are not supported.")
                gammas[e] += abs(decay_amplitude)**2
                if e in Q_set and g in P_set:
                    if basis.states[g].energy >= basis.states[e].energy:
                        raise NotImplementedError(f"The Lindblad element {basis.states[e].name} -> {basis.states[g].name} out of "
                                                  f"an eliminated state is not an emission (the kept state is not lower); "
                                                  f"eliminated states must decay into lower-lying kept states.")
                    channel.append((g, e, decay_amplitude, rate))
                elif e in Q_set and g in Q_set:
                    if g == e:
                        raise NotImplementedError(f"Dephasing of the eliminated state {basis.states[e].name} (a diagonal Lindblad "
                                                  f"element) is not supported: it is not a decay into kept states.")
                    raise NotImplementedError(f"Decay among eliminated states ({basis.states[e].name} -> "
                                              f"{basis.states[g].name}) is not supported.")
                elif e in P_set and g in Q_set:
                    raise NotImplementedError(f"Decay from a kept state into an eliminated state ({basis.states[e].name} -> "
                                              f"{basis.states[g].name}) is not supported.")
                else:
                    unchanged.append((g, e, decay_amplitude, rate))
            lindblad_channels.append(channel)
            unchanged_lindblad.append(unchanged)
            matrix = operator.get_matrix(0.)
            matrix = (matrix.toarray() if hasattr(matrix, 'toarray') else np.asarray(matrix))[:, Q]
            decay_of_Q += matrix.conj().T @ matrix

        # The eliminated block uses only the diagonal of sum_L L^dagger L; warn if its off-diagonal part is significant.
        diagonal = np.max(np.abs(np.diag(decay_of_Q)), initial=0.)
        off_diagonal = np.max(np.abs(decay_of_Q - np.diag(np.diag(decay_of_Q))), initial=0.)
        if diagonal > 0. and off_diagonal > 1e-6 * diagonal:
            warnings.warn(f"Adiabatic elimination: sum L^dagger L has off-diagonal elements among eliminated states "
                          f"({off_diagonal / diagonal:.2g} of the largest decay rate), e.g. from an incomplete set of ground "
                          f"levels; only its diagonal is used.", stacklevel=3)
        return gammas, lindblad_channels, unchanged_lindblad

    def _compute_denominators(self, couplings_to_Q: dict, energies: np.ndarray, gammas: np.ndarray) -> tuple[dict, float]:
        """ The couplings to eliminated states with their denominators D (second order perturbation theory, see class docstring): 
                    D_k(p, q) = E_p - E_q + w_k + i Gamma_q / 2,
             stored as {q: [(p, v, w, D)]}, and max |v / D|. Raises for a resonant coupling and warns if max |v / D| exceeds validity_threshold. """
        couplings_with_denominators, max_ratio = {}, 0.
        for q, terms in couplings_to_Q.items():
            couplings_with_denominators[q] = []
            for p, v, w in terms:
                D = energies[p] + w - energies[q] + 0.5j * gammas[q]
                if abs(D) <= SMALLEST_ENERGY_SCALE:
                    raise IonSimError(f"Coupling {self._full_hamiltonian.basis.states[p].name} -> "
                                      f"{self._full_hamiltonian.basis.states[q].name} is resonant "
                                      f"(denominator {D}); the state cannot be adiabatically eliminated.")
                max_ratio = max(max_ratio, abs(v / D))
                couplings_with_denominators[q].append((p, v, w, D))
        if max_ratio > self._validity_threshold:
            warnings.warn(f"Adiabatic elimination: max |coupling / detuning| = {max_ratio:.3g} exceeds validity_threshold "
                          f"{self._validity_threshold}; second-order results may be inaccurate.", stacklevel=3)
        return couplings_with_denominators, float(max_ratio)

    def _build_effective_hamiltonian(self, hamiltonian: Hamiltonian, unchanged_operators: list[Operator], couplings_with_denominators: dict) -> tuple:
        """ H_eff (class docstring). Returns (effective Hamiltonian, light-shift operator, averaged-out shifts, modulated
            shifts, dropped fast couplings). """
        reduced_basis, reduced_states = self._reduced_basis, self._reduced_basis.states
        reduced_frame_energies = [float(hamiltonian.rotating_frame_energies[p]) for p in self._P]
        reduced_index, n_kept = self._full_to_reduced_basis_index_map, len(self._P)
        resolution = self._frequency_resolution
        validity_threshold, rwa_rate_cutoff = self._validity_threshold, self._rwa_rate_cutoff
        time_average_oscillating_shifts = self._time_average_oscillating_shifts
        output_operators = list(unchanged_operators)

        # Second-order terms of H_eff (class docstring), summed per (reduced row, reduced column, bare rate) with row <= column.
        # The bare rate is the rate without the frame, w_k - w_l - (f_row - f_column), as a Coupling stores it.
        distinct_bare_rates = []  # see _rate_as_key
        second_order_terms = {}
        for q, terms in couplings_with_denominators.items():
            for p_l, v_l, w_l, D_l in terms:            # bra side: <p_l| V^dagger |q>
                for p_k, v_k, w_k, D_k in terms:        # ket side: <q| V |p_k>
                    row, column = reduced_index[p_l], reduced_index[p_k]
                    if row > column:
                        continue  # the conjugate (p_k, p_l) term is generated by the swapped pair
                    amplitude = 0.5 * np.conj(v_l) * v_k * (1. / D_k + 1. / np.conj(D_l))
                    bare_rate = w_k - w_l - (reduced_frame_energies[row] - reduced_frame_energies[column])
                    key = (row, column, _rate_as_key(bare_rate, distinct_bare_rates, resolution))
                    second_order_terms[key] = second_order_terms.get(key, 0.) + amplitude

        # Sort them into light shifts (static diagonal terms), oscillating shifts (dynamic diagonal terms), couplings (off-diagonal terms) and dropped fast couplings. 
        #   For a diagonal term, the "bare" rate is the rate in the frame.
        light_shifts = np.zeros(n_kept)
        second_order_couplings = {}  # bare rate -> list of Coupling, one CouplingOperator each
        averaged_out_shifts, modulated_shifts, dropped_fast_couplings = [], [], []
        for (row, column, bare_rate), amplitude in second_order_terms.items():
            if abs(amplitude) < SMALLEST_ENERGY_SCALE:
                continue
            rate = bare_rate + reduced_frame_energies[row] - reduced_frame_energies[column]  # in the frame
            # Faster than the rotating wave approximation (rwa) cutoff: couplings are dropped, diagonal terms averaged out
            fast = rwa_rate_cutoff is not None and abs(rate) > rwa_rate_cutoff

            # Build CouplingOperator
            if row != column:
                if fast:
                    dropped_fast_couplings.append({'row_state': reduced_states[row], 'column_state': reduced_states[column],
                                                   'amplitude': amplitude, 'frame_shifted_rate': rate})
                else:
                    second_order_couplings.setdefault(bare_rate, []).append(Coupling(
                        row_state=reduced_states[row], column_state=reduced_states[column], strength=amplitude,
                        oscillation_rate=bare_rate))

            # For light shifts, use static light shift if the rate is not resolved (same as zero rate) 
            #   Dynamics light shifts are treated using time averaging or a modulation function  
            elif abs(rate) <= resolution:
                light_shifts[row] += np.real(amplitude)
            elif rate > 0.:  # the term at -rate is its complex conjugate
                epsilon = 2. * abs(amplitude) / rate  # phase excursion neglected by time-averaging
                average = fast or (epsilon <= validity_threshold if time_average_oscillating_shifts is None
                                   else time_average_oscillating_shifts)
                shift_term = {'state': reduced_states[row], 'amplitude': amplitude, 'rate': rate, 'epsilon': epsilon}
                if average:
                    averaged_out_shifts.append(shift_term)
                else:
                    modulated_shifts.append(shift_term)
                    shift = EnergyShift.from_state(reduced_states[row], 2. * abs(amplitude))
                    output_operators.append(EnergyShiftOperator(reduced_basis, [shift], _cosine(rate, np.angle(amplitude))))
        for couplings in second_order_couplings.values():
            output_operators.append(CouplingOperator(reduced_basis, couplings))
        # Build energy shift operator for light shifts
        light_shift_operator = EnergyShiftOperator.from_vector(reduced_basis, light_shifts)
        if light_shift_operator.elements:
            output_operators.append(light_shift_operator)

        large = [term for term in averaged_out_shifts if term['epsilon'] > validity_threshold]
        if large:
            worst = max(large, key=lambda term: term['epsilon'])
            warnings.warn(f"Adiabatic elimination: {len(large)} time-averaged oscillating shift(s) have 2|a| / w above "
                          f"validity_threshold {validity_threshold} (largest {worst['epsilon']:.3g}, {worst['state'].name} at "
                          f"w = {worst['rate']:.4g} rad/s); time_average_oscillating_shifts=None or False keeps them.", stacklevel=3)

        # Build and return effective Hamiltonian model  
        effective_hamiltonian = Hamiltonian(reduced_basis, output_operators, reduced_frame_energies, hamiltonian.sparse)
        return effective_hamiltonian, light_shift_operator, averaged_out_shifts, modulated_shifts, dropped_fast_couplings

    def _build_effective_dissipator(self, dissipator: Dissipator | None, lindblad_channels: list, unchanged_lindblad: list,
                                    couplings_with_denominators: dict) -> tuple:
        """ L_eff (class docstring): one Lindblad operator per photon-frequency group of the elements of each input Lindblad
            operator, each element with its own time dependence. Returns (effective Dissipator or None, scattering
            matrices by frequency, dropped counter-rotating scattering rates, max secular ratio). """
        reduced_basis, reduced_index, n_kept = self._reduced_basis, self._full_to_reduced_basis_index_map, len(self._P)
        dropped_rates = np.zeros(n_kept)  # dropped counter-rotating scattering rate out of each kept state
        if dissipator is None:
            dropped_rates.flags.writeable = False
            return None, [], dropped_rates, 0.
        rotating_frame_energies = np.asarray(dissipator.rotating_frame_energies, dtype=float)  
        reduced_frame_energies = [float(rotating_frame_energies[p]) for p in self._P]
        freq_resolution, validity_threshold = self._frequency_resolution, self._validity_threshold
        state_energies = np.array([state.energy for state in dissipator.basis.states])

        def photon_frequency(g: int, p: int, rate: float) -> float:
            """ Frequency of the photon emitted with the element |g><p| e^{-i rate t} (rate in the frame); independent of the
                frame, since the rate carries the frame energies f_g - f_p instead of the transition energy E_p - E_g. """
            return rate - (rotating_frame_energies[g] - rotating_frame_energies[p]) + (state_energies[p] - state_energies[g])

        distinct_photon_frequencies = []  
        max_secular_ratio = 0.
        scattering_matrices_by_frequency, lindblad_operators = [], []
        # Sum over all dissipation channels, including couplings from eliminated space and kept space 
            #L_eff(g, p)  = L(g, p) + sum_q sum_k lambda_gq v_k / D_k(p, q) e^{-i (r_gq + w_k) t}
            # double sum represents two-photon scattering channels: p couples to q via coupling k, then q decays to g   
        for channel, unchanged in zip(lindblad_channels, unchanged_lindblad):
            # Organize operators by associated frequency change of the dissipation, book-keeping scattering processes vs. others (dynamics in the kept space)
            scattering, all_elements = {}, {}

            # Sum over channels and unpack each channel from p --> q --> g via coupling k then decay 
            for g, q, decay_amplitude, rate in channel:                       # decay from eliminated state q -> kept state g
                for p, v, w, D in couplings_with_denominators.get(q, []):     # coupling from kept state p -> eliminated state q, <q|H|p> = v e^{-iwt}
                    scattering_amplitude = decay_amplitude * v / D
                    total_rate = rate + w
                    nu = photon_frequency(g, p, total_rate)
                    if nu < 0.:
                        # Excitation by a counter-rotating drive term followed by emission: the Lindblad (rotating-wave)
                        # emission model has no such process (the counter-rotating Kramers-Heisenberg term, emission
                        # before absorption, is outside it), so these paths are dropped and their incoherent rate reported.
                        dropped_rates[reduced_index[p]] += abs(scattering_amplitude)**2
                        continue
                    nu = _rate_as_key(nu, distinct_photon_frequencies, freq_resolution)
                    for elements in (scattering, all_elements):
                        entry = elements.setdefault(nu, {}).setdefault((reduced_index[g], reduced_index[p]), [0., total_rate])
                        entry[0] += scattering_amplitude
            for g, e, decay_amplitude, rate in unchanged:
                nu = _rate_as_key(photon_frequency(g, e, rate), distinct_photon_frequencies, freq_resolution)
                entry = all_elements.setdefault(nu, {}).setdefault((reduced_index[g], reduced_index[e]), [0., rate])
                entry[0] += decay_amplitude

            for nu, entries in sorted(scattering.items()):
                matrix = _matrix_from_entries(entries, n_kept)
                if np.max(np.abs(matrix)) >= SMALLEST_ENERGY_SCALE:
                    matrix.flags.writeable = False
                    scattering_matrices_by_frequency.append((matrix, nu))
            # Set up dissipation groups: (norm, photon frequency) for the effective operators  
            groups = []  
            for nu, entries in sorted(all_elements.items()):
                matrix = _matrix_from_entries(entries, n_kept)
                if np.max(np.abs(matrix)) < SMALLEST_ENERGY_SCALE:
                    continue
                groups.append((np.linalg.norm(matrix, 2), nu))
                lindblad_operators.append(_lindblad_operator(reduced_basis, nu, entries, reduced_frame_energies, freq_resolution,
                                                            dissipator.sparse))
            # compute and then check max secular ratio to check approximation  
            for i, (norm_i, nu_i) in enumerate(groups):
                for norm_j, nu_j in groups[i + 1:]:
                    max_secular_ratio = max(max_secular_ratio, norm_i * norm_j / abs(nu_i - nu_j))
        if max_secular_ratio > validity_threshold:
            warnings.warn(f"Adiabatic elimination: scattering operators at different photon frequencies are kept separate "
                          f"(secular approximation) although ||L_i|| ||L_j|| / |nu_i - nu_j| = {max_secular_ratio:.3g} "
                          f"exceeds validity_threshold {validity_threshold}.", stacklevel=3)

        # Build effective dissipator if dissipation processes are present 
        effective_dissipator = (Dissipator(reduced_basis, lindblad_operators, reduced_frame_energies, dissipator.sparse)
                                if lindblad_operators else None)
        dropped_rates.flags.writeable = False
        return effective_dissipator, scattering_matrices_by_frequency, dropped_rates, float(max_secular_ratio)


### Helper functions
def _rate_as_key(rate: float, distinct_rates: list[float], frequency_resolution: float) -> float:
    """ rate, standardized as a dictionary key: two rates closer than frequency_resolution are equal up to floating-point error so they must give the same key.

        distinct_rates holds the keys returned so far for one dictionary (the caller starts it empty). 
        Returns the key in distinct_rates within frequency_resolution of rate if there is one; otherwise rate itself, which becomes a new key. """
    for key in distinct_rates:
        if abs(rate - key) <= frequency_resolution:
            return key
    distinct_rates.append(rate)
    return rate

def _matrix_from_entries(entries: dict, size: int) -> Matrix: 
    matrix = np.zeros((size, size), dtype=complex)
    for (row, column), (amplitude, _) in entries.items():
        matrix[row, column] = amplitude
    return matrix

def _lindblad_operator(reduced_basis: StandardBasis, nu: float, entries: dict, reduced_frame_energies: list[float],
                       resolution: float, sparse: bool) -> MultiOperator:
    """ One Lindblad operator from the merged elements {(row, column): [amplitude, total rate R]} of one photon-frequency
        group nu. The overall phase e^{-i nu t} drops out of the master equation, so each element keeps the time dependence
        e^{-i (R - nu) t} relative to it (in the frame). Diagonal elements are static energy shifts; off-diagonal elements
        are couplings with the bare rate that the frame shift turns into R - nu. The bare rate depends on the pair of states
        (for example +/- the splitting of two ground states that scatter into each other at the same nu), and a
        CouplingOperator has one rate, so the Lindblad operator is a MultiOperator of one CouplingOperator per bare rate
        (equal within resolution share one, see _rate_as_key) and one EnergyShiftOperator for the diagonal. """
    states = reduced_basis.states
    energy_shifts, couplings_by_bare_rate, distinct_bare_rates = [], {}, []
    for (row, column), (amplitude, rate) in entries.items():
        if abs(amplitude) < SMALLEST_ENERGY_SCALE:
            continue
        relative_rate = rate - nu
        if row == column:
            if abs(relative_rate) > resolution:
                raise IonSimError(f"Diagonal Lindblad element of {states[row].name} oscillates relative to its photon frequency "
                                  f"({relative_rate} rad/s).")
            energy_shifts.append(EnergyShift(row_state=states[row], column_state=states[row], strength=complex(amplitude)))
        else:
            bare_rate = _rate_as_key(relative_rate - (reduced_frame_energies[row] - reduced_frame_energies[column]),
                                  distinct_bare_rates, resolution)
            couplings_by_bare_rate.setdefault(bare_rate, []).append(Coupling(row_state=states[row], column_state=states[column], strength=complex(amplitude), oscillation_rate=bare_rate))
    operators = [CouplingOperator(reduced_basis, couplings) for couplings in couplings_by_bare_rate.values()]
    if energy_shifts:
        operators.insert(0, EnergyShiftOperator(reduced_basis, energy_shifts))
    return MultiOperator(reduced_basis, operators, reduced_frame_energies, sparse)


def _cosine(rate: float, phase: float):
    """ cos(rate t - phase), so that 2|a| cos(rate t - arg a) = a e^{-i rate t} + c.c. """
    def modulation(t: float) -> float:
        return np.cos(rate * t - phase)
    return modulation
