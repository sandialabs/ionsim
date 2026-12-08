#***************************************************************************************************
# Copyright 2026 National Technology & Engineering Solutions of Sandia, LLC (NTESS).
# Under the terms of Contract DE-NA0003525 with NTESS, the U.S. Government retains certain rights
# in this software.
# Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except
# in compliance with the License. You may obtain a copy of the License at
# http://www.apache.org/licenses/LICENSE-2.0 or in the LICENSE.md file in the root IonSim directory.
#***************************************************************************************************

""" AdiabaticEliminator: adiabatic elimination of levels, which produces an effective Hamiltonian (and Dissipator) from a
    higher-dimensional Hamiltonian (and Dissipator).

    Adiabatic elimination of far-detuned levels at second order in the couplings to them for continuous-wave drives. 
    The kept states P and eliminated states Q are split by levels; the reduced basis is the product basis without those levels.

    Input. The Hamiltonian and the Lindblad operators are read from their stored entries. 
        H(t) = sum_entries strength * mod_function(t) * exp(-i rate t) |row><column|,
            with rate the frame-shifted rate and mod_function the modulation function of each entry's term (None if
            unmodulated).

    Effective operators (formalism of Reiter and Sorensen, PRA 85, 032111 (2012), generalized to one resolvent per drive frequency). 
        With the complex denominators:

        D_k(p, q) = E_p - E_q + w_k + i Gamma_q / 2

            where E_j is the frame-shifted energy of state j, i.e. E_j |j><j| after frame-shifting.
            w_k is the oscillation rate of coupling k from state p to state q: <q|H|p> = v_k exp(-i w_k t).

            for the term k from p to q:
        H_eff(p, p') = H_PP(p, p') + 1/2 sum_q sum_{k, l} conj(v_l) v_k [1/D_k(p', q) + 1/conj(D_l(p, q))] exp(-i (w_k - w_l) t)
        L_eff(g, p)  = L_PP(g, p) + sum_q sum_k lambda_{g q} v_k / D_k(p, q) exp(-i (r_{gq} + w_k) t)

    where l runs over terms from p, k over terms from p'. For Gamma = 0, H_eff is second-order Schrieffer-Wolff theory for
    each drive frequency; It gives the two-photon couplings and the light shifts (e.g. Omega_1 conj(Omega_2) / (4 Delta)
    for a Lambda system with couplings Omega/2). L_eff describes Raman (p -> g != p) and Rayleigh (g = p) scattering.

    Effective Hamiltonian terms are grouped by their total rate. The elements of each input Lindblad operator (scattering
    through eliminated states and decay among kept states) are grouped by the frequency of the emitted photon, which does
    not depend on the frame: elements of one group are indistinguishable and added coherently. 
    
    Secular approximation: groups at different photon frequencies are distinguishable and kept as separate operators.  
        (valid when the photon-frequency difference of two groups exceeds their scattering amplitudes)

    Diagonal effective terms that oscillate at a beat rate w, a e^{-iwt} + c.c. (e.g. from two drives of one transition),
    can be replaced by their time average. This neglects phase excursions of size epsilon = 2|a| / w and relative
    corrections of order epsilon^2. 

    Counter-rotating drive terms (Lasers with include_counter_rotating=True) are ordinary drive terms here: they
    add their second-order contributions to light shifts and two-photon couplings (Bloch-Siegert-type corrections, e.g.
    -|Omega~|^2 / (4 (omega + omega_0)) per path). Scattering stays at the rotating-wave level: a path excited by a
    counter-rotating term would emit a photon of negative frequency in the Lindblad emission model. 

    Validity: |v / D| << 1 for every term, time-averaged oscillating shifts with 2|a| / w << 1. The three small parameters are compared with one validity_threshold. 

    The eliminated block uses the diagonal of sum_L L^dagger L as its decay rates.
"""

from __future__ import annotations

import warnings
from typing import Callable

import numpy as np

from ionsim.basis import StandardBasis
from ionsim.degree_of_freedom import AtomicStructure
from ionsim.energy_level import EnergyEigenstate, EnergyLevel
from ionsim.operators import Coupling, CouplingOperator, EnergyShift, EnergyShiftOperator, GeneralOperator
from ionsim.multi_operator import MultiOperator
from ionsim.hamiltonian import Hamiltonian
from ionsim.lindbladian import Dissipator
from ionsim.ionsim_error import IonSimError
from ionsim.config import SMALLEST_ENERGY_SCALE, RELATIVE_FREQUENCY_RESOLUTION


class AdiabaticEliminator:
    """ Adiabatic elimination of levels from a Hamiltonian (and optionally a Dissipator). 

        The elimination runs on construction: 
            effective_model = AdiabaticEliminator(full_hamiltonian, levels_to_eliminate, full_dissipator)
            Lindbladian(effective_model.effective_hamiltonian, effective_model.effective_dissipator).evolve_supervector(...)

        Results:
            effective model: effective_hamiltonian, effective_dissipator, reduced_basis, kept_states, eliminated_states
            light shifts and scattering: light_shifts, scattering_operators
            approximations made: max_perturbation_ratio, max_secular_ratio, time_averaged_oscillating_shifts,
                kept_oscillating_shifts, dropped_fast_terms, dropped_counter_rotating_scattering_rate

        Inputs: full_hamiltonian, levels_to_eliminate, full_dissipator, validity_threshold,
            time_average_oscillating_shifts, rwa_rate_cutoff, and the numerical frequency_resolution.

        Queries for kept states (a state of reduced_basis, the same state of the full basis, or its index):
            light_shift_of_state, differential_light_shift_between_states, scattering_rate_of_state,
            rayleigh_scattering_rate_of_state, raman_scattering_rate_of_state and elastic_dephasing_rate_between_states.
    """

    def __init__(self, full_hamiltonian: Hamiltonian, levels_to_eliminate: list[EnergyLevel], full_dissipator: Dissipator | None = None,
                 *, validity_threshold: float = 0.1, time_average_oscillating_shifts: bool | None = None, rwa_rate_cutoff: float | None = None):
        """ Adiabatically eliminate levels from a Hamiltonian (and optionally a spontaneous-emission Dissipator).

                - full_hamiltonian: Hamiltonian on a StandardBasis

                - levels_to_eliminate: list of (atomic) levels to eliminate, matched by name in every AtomicStructure DOF of
                    the basis so levels of one atom also select the same levels of identical atoms. Every basis state
                    containing one of them is eliminated.

                - full_dissipator: optional Dissipator on the same basis and frame as the Hamiltonian

                - validity_threshold: the largest accepted value of the small parameters of the approximations.

                - time_average_oscillating_shifts: treatment of diagonal effective terms a e^{-iwt} + c.c. at nonzero beat
                    rates w:
                        None (default): replace a term by its time average (zero) if epsilon = 2|a| / w <= validity_threshold,
                            otherwise keep it as a modulated energy shift;
                        True: replace every such term by its time average (a time-independent effective model if there
                            are no other time-dependent terms); warns for terms with epsilon > validity_threshold;
                        False: keep every such term.
                    Averaging neglects phase excursions of size epsilon and relative corrections of order epsilon^2.

                - rwa_rate_cutoff: if given (rad/s), also drop effective Hamiltonian terms whose rate in the Hamiltonian's
                    frame exceeds it, e.g. cross terms of two Raman beams at twice the qubit frequency, which make the
                    effective model stiff. Dropped terms are reported in dropped_fast_terms.
        """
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
        self._levels_to_eliminate = list(levels_to_eliminate)
        self._full_dissipator = full_dissipator
        self._validity_threshold = validity_threshold
        self._time_average_oscillating_shifts = None if time_average_oscillating_shifts is None else bool(time_average_oscillating_shifts)
        self._rwa_rate_cutoff = rwa_rate_cutoff

        # 2. Split the basis into kept states P (in reduced-basis order) and eliminated states Q, and build the reduced basis
        self._P, self._Q, self._reduced_basis = self._partition_basis(full_hamiltonian.basis, self._levels_to_eliminate)
        self._full_to_reduced_basis_index_map = {p: a for a, p in enumerate(self._P)}

        # 3. Determine frequency resolution: rates closer than it are treated as equal
        self._frequency_resolution = self._compute_frequency_resolution(full_hamiltonian, full_dissipator)

        # 4. Read the Hamiltonian: energies, terms among kept states, and couplings to eliminated states
        energies, modulated_diagonals, unchanged_couplings, couplings_to_Q = self._read_hamiltonian(full_hamiltonian)

        # 5. Read the dissipator: decay rates of eliminated states, scattering channels, and decay among kept states
        gammas, lindblad_channels, unchanged_lindblad = self._read_dissipator(full_dissipator)

        # 6. Denominators D = E_p + w - E_q + i Gamma_q / 2 of the couplings to eliminated states, and the expansion parameter
        couplings_with_denominators, self._max_perturbation_ratio = self._compute_denominators(couplings_to_Q, energies, gammas)

        # 7. Effective Hamiltonian: terms among kept states plus the second-order terms
        (self._effective_hamiltonian, self._light_shifts, self._time_averaged_oscillating_shifts,
         self._kept_oscillating_shifts, self._dropped_fast_terms) = self._build_effective_hamiltonian(
            full_hamiltonian, energies, modulated_diagonals, unchanged_couplings, couplings_with_denominators)

        # 8. Effective dissipator: scattering through eliminated states plus decay among kept states
        (self._effective_dissipator, self._scattering_operators, self._dropped_counter_rotating_scattering_rate,
         self._max_secular_ratio) = self._build_effective_dissipator(
            full_dissipator, lindblad_channels, unchanged_lindblad, couplings_with_denominators)

    # ---- Inputs ----
    @property
    def full_hamiltonian(self) -> Hamiltonian:
        """ The full Hamiltonian. """
        return self._full_hamiltonian

    @property
    def levels_to_eliminate(self) -> list[EnergyLevel]:
        """ The levels requested for elimination. """
        return list(self._levels_to_eliminate)

    @property
    def full_dissipator(self) -> Dissipator | None:
        """ The full Dissipator, or None. """
        return self._full_dissipator

    @property
    def validity_threshold(self) -> float:
        """ The largest accepted value of the small parameters of the approximations (see __init__). """
        return self._validity_threshold

    @property
    def time_average_oscillating_shifts(self) -> bool | None:
        """ Treatment of oscillating diagonal terms: None (automatic), True (time-average) or False (keep); see __init__. """
        return self._time_average_oscillating_shifts

    @property
    def frequency_resolution(self) -> float:
        """ Frequency resolution (rad/s): frequencies (rates) closer than this are treated as equal, which absorbs the
            floating-point error of rates built from optical-scale numbers. It is config.RELATIVE_FREQUENCY_RESOLUTION
            times the largest frequency of the problem. """
        return self._frequency_resolution

    @property
    def rwa_rate_cutoff(self) -> float | None:
        """ Rate (rad/s) above which effective Hamiltonian terms are dropped, or None; see __init__. """
        return self._rwa_rate_cutoff

    # ---- Results ----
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
    def reduced_basis(self) -> StandardBasis:
        """ Product basis without the eliminated levels. """
        return self._reduced_basis

    @property
    def kept_states(self) -> list[EnergyEigenstate]:
        """ States of the original basis that are kept; kept_states[i] corresponds to reduced_basis.states[i]. """
        return [self._full_hamiltonian.basis.states[i] for i in self._P]

    @property
    def eliminated_states(self) -> list[EnergyEigenstate]:
        """ States of the original basis that are eliminated. """
        return [self._full_hamiltonian.basis.states[i] for i in self._Q]

    @property
    def light_shifts(self) -> np.ndarray:
        """ Static diagonal shift (rad/s) of each reduced state induced by the elimination (read-only array), i.e. the AC
            Stark shifts in the bare-state basis (not the eigenvalue shifts of resonantly coupled kept states). """
        return self._light_shifts

    @property
    def max_perturbation_ratio(self) -> float:
        """ max |v / D| over all eliminated couplings; the expansion parameter. """
        return self._max_perturbation_ratio

    @property
    def time_averaged_oscillating_shifts(self) -> list[tuple]:
        """ (reduced state, amplitude a, rate w, epsilon = 2|a|/w) for diagonal terms a e^{-iwt} + c.c. replaced by their
            time average (zero). """
        return list(self._time_averaged_oscillating_shifts)

    @property
    def kept_oscillating_shifts(self) -> list[tuple]:
        """ (reduced state, amplitude a, rate w, epsilon = 2|a|/w) for diagonal terms a e^{-iwt} + c.c. kept as modulated
            energy shifts 2|a| cos(w t - arg a). """
        return list(self._kept_oscillating_shifts)

    @property
    def max_secular_ratio(self) -> float:
        """ max ||L_i|| ||L_j|| / |nu_i - nu_j| over the photon-frequency groups of each input Lindblad operator (0 without
            a dissipator); the small parameter of keeping the groups as separate Lindblad operators. """
        return self._max_secular_ratio

    @property
    def dropped_fast_terms(self) -> list[tuple]:
        """ (reduced state, reduced state, amplitude, rate) for terms dropped above rwa_rate_cutoff (upper triangle; each
            term also has its Hermitian conjugate). """
        return list(self._dropped_fast_terms)

    @property
    def dropped_counter_rotating_scattering_rate(self) -> float:
        """ Summed |amplitude|^2 (1/s) of scattering paths excited by counter-rotating drive terms (negative photon
            frequency), which are dropped; see the module notes on counter-rotating terms. """
        return self._dropped_counter_rotating_scattering_rate

    @property
    def scattering_operators(self) -> list[tuple[np.ndarray, float]]:
        """ Effective jump-operator matrices (read-only arrays) on the reduced basis, one per photon-frequency group of each
            input Lindblad operator, each with the photon frequency of its group (rad/s). """
        return list(self._scattering_operators)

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
        """ Static light shift (rad/s) of a kept state induced by the elimination: its diagonal shift in the bare-state
            basis (see light_shifts). """
        return float(self._light_shifts[self._index_of_state(state)])

    def differential_light_shift_between_states(self, state_1: EnergyEigenstate | int, state_2: EnergyEigenstate | int) -> float:
        """ Differential light shift (rad/s) of two kept states induced by the elimination: 
                light_shift_of_state(state_1) - light_shift_of_state(state_2),

            It is the static diagonal shift in the bare-state basis only: energy shifts of the input Hamiltonian and
            oscillating shifts (time-averaged or kept) are not included. 
        """
        return self.light_shift_of_state(state_1) - self.light_shift_of_state(state_2)

    def scattering_rate_of_state(self, state: EnergyEigenstate | int) -> float:
        """ Total photon-scattering rate (1/s) out of a reduced-basis state, sum_L sum_g |L_eff(g, p)|^2. """
        p = self._index_of_state(state)
        return float(sum(np.sum(np.abs(matrix[:, p])**2) for matrix, _ in self._scattering_operators))

    def rayleigh_scattering_rate_of_state(self, state: EnergyEigenstate | int) -> float:
        """ Elastic (Rayleigh) scattering rate (1/s) of a reduced-basis state: sum_L |L_eff(p, p)|^2. """
        p = self._index_of_state(state)
        return float(sum(np.abs(matrix[p, p])**2 for matrix, _ in self._scattering_operators))

    def raman_scattering_rate_of_state(self, state: EnergyEigenstate | int, final_state: EnergyEigenstate | int | None = None) -> float:
        """ Inelastic (Raman) scattering rate (1/s) out of a reduced-basis state, to final_state or to all other states. """
        p = self._index_of_state(state)
        if final_state is None:
            return self.scattering_rate_of_state(p) - self.rayleigh_scattering_rate_of_state(p)
        g = self._index_of_state(final_state)
        if g == p:
            raise IonSimError("The final state of Raman scattering must differ from the initial state.")
        return float(sum(np.abs(matrix[g, p])**2 for matrix, _ in self._scattering_operators))

    def elastic_dephasing_rate_between_states(self, state_a: EnergyEigenstate | int, state_b: EnergyEigenstate | int) -> float:
        """ Decay rate (1/s) of the coherence between two reduced states caused by elastic scattering alone:
            1/2 sum_L |L_eff(a, a) - L_eff(b, b)|^2 (only scattering that distinguishes the states dephases them). """
        a, b = self._index_of_state(state_a), self._index_of_state(state_b)
        return float(0.5 * sum(np.abs(matrix[a, a] - matrix[b, b])**2 for matrix, _ in self._scattering_operators))

    # ---- Steps of the elimination, called in order by __init__ ----
    # Each step receives the object it works on and the results of earlier steps as arguments, and returns its own results.
    # The split of the basis (_P, _Q, _reduced_basis, _full_to_reduced_basis_index_map; step 2) and the frequency
    # resolution (step 3) are read from the instance.
    def _partition_basis(self, basis: StandardBasis, levels_to_eliminate: list[EnergyLevel]) -> tuple[list[int], list[int], StandardBasis]:
        """ Split the basis into kept and eliminated states and build the reduced basis. Levels are matched by name in
            every AtomicStructure DOF; kept states are matched to the reduced basis by their components. Returns (full-basis
            indices of the kept states in reduced-basis order, full-basis indices of the eliminated states, reduced basis). """
        if not levels_to_eliminate:
            raise IonSimError("Specify at least one level to eliminate.")
        names = {level.name for level in levels_to_eliminate}
        eliminated_levels = [level for dof in basis.degrees_of_freedom if isinstance(dof, AtomicStructure)
                             for level in dof.energy_levels if level.name in names]
        missing = sorted(names - {level.name for level in eliminated_levels})
        if missing:
            raise IonSimError(f"Levels {missing} are not in any AtomicStructure degree of freedom of the basis.")

        eliminated_ids = {id(level) for level in eliminated_levels}
        Q = [i for i, state in enumerate(basis.states) if any(id(c) in eliminated_ids for c in state.components)]
        kept = [i for i in range(len(basis.states)) if i not in set(Q)]
        if not kept:
            raise IonSimError("Eliminating these levels leaves no states in the reduced basis.")

        reduced_basis = basis.build_subspace_basis_from_levels_to_project(eliminated_levels)
        if len(reduced_basis.states) != len(kept):
            raise IonSimError("The reduced basis must be the product basis of the kept levels; eliminating these levels does "
                              "not leave a product basis.")
        lookup = {tuple(id(c) for c in state.components): index for index, state in enumerate(reduced_basis.states)}
        reduced_index = {}
        for i in kept:
            key = tuple(id(c) for c in basis.states[i].components)
            if key not in lookup:
                raise IonSimError(f"Kept state {basis.states[i].name} is not in the reduced basis.")
            reduced_index[i] = lookup[key]
        return sorted(kept, key=lambda i: reduced_index[i]), Q, reduced_basis

    def _compute_frequency_resolution(self, hamiltonian: Hamiltonian, dissipator: Dissipator | None) -> float:
        """ Frequency resolution: config.RELATIVE_FREQUENCY_RESOLUTION times the largest frequency of the problem (state and
            frame energies, and the rates of the stored entries of the Hamiltonian and the Lindblad operators). Rates
            closer than it are treated as equal. """
        scales = [np.max(np.abs([state.energy for state in hamiltonian.basis.states])),
                  np.max(np.abs(hamiltonian.rotating_frame_energies)),
                  np.max(np.abs(hamiltonian.coo_entries.rates), initial=0.)]
        if dissipator is not None:
            scales += [np.max(np.abs(operator.coo_entries.rates), initial=0.) for operator in dissipator.lindblad_operators]
        return RELATIVE_FREQUENCY_RESOLUTION * max(max(scales), SMALLEST_ENERGY_SCALE)

    def _read_hamiltonian(self, hamiltonian: Hamiltonian) -> tuple[np.ndarray, dict, list, dict]:
        """ Sort the Hamiltonian's stored entries, strength mod_function(t) e^{-i rate t} |row><column|, by the states they
            connect. Returns
                energies: static diagonal (frame-shifted energies plus static shifts) of the full basis,
                modulated_diagonals: id(mod_function) -> (mod_function, diagonal vector on the reduced basis), the modulated
                    energy shifts of kept states,
                unchanged_couplings: (reduced row, reduced column, strength, rate, mod_function) for the couplings among
                    kept states, which the elimination leaves unchanged; reduced row < reduced column (the Hamiltonian adds
                    the Hermitian conjugate),
                couplings_to_Q: q -> list of (p, v, w), the couplings <q|H|p> = v e^{-iwt} from kept states p to eliminated
                    states q, in the notation of the module docstring. """
        basis, reduced_index = hamiltonian.basis, self._full_to_reduced_basis_index_map
        P_set, Q_set = set(self._P), set(self._Q)
        static_diagonal = np.zeros(len(basis.states), dtype=complex)
        modulated_diagonals = {}
        unchanged_couplings = []
        couplings_to_Q = {q: [] for q in self._Q}
        for row, column, strength, rate, mod_function in _stored_entries(hamiltonian):
            if row == column:
                if abs(rate) > SMALLEST_ENERGY_SCALE:
                    raise IonSimError(f"Diagonal Hamiltonian entry of {basis.states[row].name} oscillates at rate {rate}; "
                                      f"expected a static or modulated energy shift.")
                if mod_function is None:
                    static_diagonal[row] += strength
                elif row in Q_set:
                    raise NotImplementedError("Modulated energy shifts of eliminated states are not supported (CW only).")
                else:
                    _, diagonal = modulated_diagonals.setdefault(id(mod_function),
                                                                 (mod_function, np.zeros(len(self._P), dtype=complex)))
                    diagonal[reduced_index[row]] += strength
            elif row in P_set and column in P_set:
                reduced_row, reduced_column = reduced_index[row], reduced_index[column]
                if reduced_row < reduced_column:   # the entry at (column, row) is its Hermitian conjugate
                    unchanged_couplings.append((reduced_row, reduced_column, strength, rate, mod_function))
            elif row in Q_set and column in Q_set:
                raise NotImplementedError(f"Couplings among eliminated states ({basis.states[row].name} <-> "
                                          f"{basis.states[column].name}) are not supported; this needs the resolvent of "
                                          f"the eliminated block.")
            else:
                if mod_function is not None:
                    raise NotImplementedError("Modulated couplings to eliminated states are not supported (CW drives only).")
                if row in Q_set:  # <q|H|p> = v e^{-iwt} with q = row, p = column; the entry <p|H|q> is its Hermitian conjugate
                    couplings_to_Q[row].append((column, strength, rate))
        return np.real(static_diagonal), modulated_diagonals, unchanged_couplings, couplings_to_Q

    def _read_dissipator(self, dissipator: Dissipator | None) -> tuple[np.ndarray, list, list]:
        """ Sort the dissipator's stored entries. Each Lindblad element decay_amplitude e^{-i rate t} |g><e| is the decay of
            state e into state g at the partial rate |decay_amplitude|^2. Returns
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
        for operator in dissipator.lindblad_operators:
            channel, unchanged = [], []
            for g, e, decay_amplitude, rate, mod_function in _stored_entries(operator):
                if mod_function is not None:
                    raise NotImplementedError("Modulated Lindblad operators are not supported.")
                gammas[e] += abs(decay_amplitude)**2
                if e in Q_set and g in P_set:
                    channel.append((g, e, decay_amplitude, rate))
                elif e in Q_set and g in Q_set:
                    if g != e:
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
        """ The couplings <q|H|p> = v e^{-iwt} to eliminated states with their complex denominators
            D(p, q) = E_p + w - E_q + i Gamma_q / 2, {q: [(p, v, w, D)]}, and the expansion parameter max |v / D|. Raises for a
            resonant coupling and warns if max |v / D| exceeds validity_threshold. """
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

    def _build_effective_hamiltonian(self, hamiltonian: Hamiltonian, energies: np.ndarray, modulated_diagonals: dict,
                                     unchanged_couplings: list, couplings_with_denominators: dict) -> tuple:
        """ The unchanged terms among kept states plus the second-order terms through eliminated states. Returns
            (effective Hamiltonian, light shifts, time-averaged oscillating shifts, kept oscillating shifts, dropped fast
            terms). """
        reduced_basis, reduced_states = self._reduced_basis, self._reduced_basis.states
        reduced_frame = [float(hamiltonian.rotating_frame_energies[p]) for p in self._P]
        reduced_index, n_kept = self._full_to_reduced_basis_index_map, len(self._P)
        resolution = self._frequency_resolution
        validity_threshold, rwa_rate_cutoff = self._validity_threshold, self._rwa_rate_cutoff
        time_average_oscillating_shifts = self._time_average_oscillating_shifts
        output_operators = []

        # Second-order terms H_eff(p_l, p_k) (module docstring; p kept, q eliminated, v the strength, w the rate and D the
        # denominator of a coupling <q|H|p> = v e^{-iwt}), keyed by (reduced row, reduced column) with row <= column, each a
        # list of (amplitude, rate).
        raw_terms = {}
        for q, terms in couplings_with_denominators.items():
            for p_l, v_l, w_l, D_l in terms:            # bra side: <p_l| V^dagger |q>
                for p_k, v_k, w_k, D_k in terms:        # ket side: <q| V |p_k>
                    row, column = reduced_index[p_l], reduced_index[p_k]
                    if row > column:
                        continue  # the conjugate (p_k, p_l) term is generated by the swapped pair
                    amplitude = 0.5 * np.conj(v_l) * v_k * (1. / D_k + 1. / np.conj(D_l))
                    raw_terms.setdefault((row, column), []).append((amplitude, w_k - w_l))

        # Sort them, summed over equal rates, into light shifts, oscillating shifts, couplings and dropped fast terms.
        light_shifts = np.zeros(n_kept)
        couplings = list(unchanged_couplings)  # (reduced row, reduced column, strength, rate, mod_function), row < column
        time_averaged_oscillating_shifts, kept_oscillating_shifts, dropped_fast_terms = [], [], []
        for (row, column), terms in raw_terms.items():
            for group in _group(terms, lambda term: term[1], resolution):
                amplitude, rate = sum(term[0] for term in group), group[0][1]
                if abs(amplitude) < SMALLEST_ENERGY_SCALE:
                    continue
                if rwa_rate_cutoff is not None and abs(rate) > rwa_rate_cutoff:
                    if row != column or rate > 0.:  # report each diagonal c.c. pair once
                        dropped_fast_terms.append((reduced_states[row], reduced_states[column], amplitude, rate))
                    continue
                if row != column:
                    couplings.append((row, column, amplitude, rate, None))
                elif abs(rate) <= resolution:
                    light_shifts[row] += np.real(amplitude)
                elif rate > 0.:  # the term at -rate is its complex conjugate
                    epsilon = 2. * abs(amplitude) / rate  # phase excursion neglected by time-averaging
                    average = (epsilon <= validity_threshold if time_average_oscillating_shifts is None
                               else time_average_oscillating_shifts)
                    if average:
                        time_averaged_oscillating_shifts.append((reduced_states[row], amplitude, rate, epsilon))
                    else:
                        kept_oscillating_shifts.append((reduced_states[row], amplitude, rate, epsilon))
                        vector = np.zeros(n_kept)
                        vector[row] = 2. * abs(amplitude)
                        output_operators.append(EnergyShiftOperator.from_vector(
                            reduced_basis, vector, modulation_function=_cosine(rate, np.angle(amplitude))))
        light_shifts.flags.writeable = False

        large = [term for term in time_averaged_oscillating_shifts if term[3] > validity_threshold]
        if large:
            worst = max(large, key=lambda term: term[3])
            warnings.warn(f"Adiabatic elimination: {len(large)} time-averaged oscillating shift(s) have 2|a| / w above "
                          f"validity_threshold {validity_threshold} (largest {worst[3]:.3g}, {worst[0].name} at "
                          f"w = {worst[2]:.4g} rad/s); time_average_oscillating_shifts=None or False keeps them.", stacklevel=3)

        # Energy shifts of kept states: the static shifts of the input (the reduced Hamiltonian adds its own H0) plus the
        # light shifts, and the modulated shifts of the input.
        H0_diagonal = np.real(np.asarray(hamiltonian.H0_H0Shifts_Hints_and_rates[0].diagonal()).ravel())
        static_shifts = (energies - H0_diagonal)[self._P]
        static_shifts[np.abs(static_shifts) <= SMALLEST_ENERGY_SCALE] = 0.
        if np.any(np.abs(static_shifts + light_shifts) > SMALLEST_ENERGY_SCALE):
            output_operators.append(EnergyShiftOperator.from_vector(reduced_basis, static_shifts + light_shifts))
        for mod_function, diagonal in modulated_diagonals.values():
            if np.any(np.abs(diagonal) > SMALLEST_ENERGY_SCALE):
                output_operators.append(EnergyShiftOperator.from_vector(reduced_basis, np.real(diagonal),
                                                                        modulation_function=mod_function))

        # Couplings among kept states (unchanged and second order): one CouplingOperator per (mod_function, bare rate), as a
        # CouplingOperator has a single rate; equal (row, column) are summed.
        def bare_rate(coupling: tuple) -> float:
            row, column, _, rate, _ = coupling
            return rate - (reduced_frame[row] - reduced_frame[column])
        def mod_function_of(coupling: tuple) -> Callable | None:
            return coupling[4]
        for group in _group(couplings, bare_rate, resolution, label_of=mod_function_of):
            strengths = {}
            for row, column, strength, _, _ in group:
                strengths[(row, column)] = strengths.get((row, column), 0.) + strength
            elements = [Coupling(row_state=reduced_states[row], column_state=reduced_states[column], strength=strength,
                                 oscillation_rate=bare_rate(group[0])) for (row, column), strength in strengths.items()
                        if abs(strength) >= SMALLEST_ENERGY_SCALE]
            if elements:
                output_operators.append(CouplingOperator(reduced_basis, elements, mod_function_of(group[0])))

        effective_hamiltonian = Hamiltonian(reduced_basis, output_operators, reduced_frame, hamiltonian.sparse)
        return (effective_hamiltonian, light_shifts, time_averaged_oscillating_shifts, kept_oscillating_shifts,
                dropped_fast_terms)

    def _build_effective_dissipator(self, dissipator: Dissipator | None, lindblad_channels: list, unchanged_lindblad: list,
                                    couplings_with_denominators: dict) -> tuple:
        """ Effective Lindblad operators. The elements of each input Lindblad operator, scattering through eliminated states
            and the unchanged decay among kept states, are grouped by the (frame-independent) frequency of the emitted photon:
            one operator per group, each element with its own time dependence, and the secular approximation between groups.
            Returns (effective Dissipator or None, scattering operators, dropped counter-rotating scattering rate, max secular
            ratio). """
        if dissipator is None:
            return None, [], 0., 0.
        reduced_basis, reduced_index, n_kept = self._reduced_basis, self._full_to_reduced_basis_index_map, len(self._P)
        frame = np.asarray(dissipator.rotating_frame_energies, dtype=float)  # the Hamiltonian's (checked in __init__)
        reduced_frame = [float(frame[p]) for p in self._P]
        resolution, validity_threshold = self._frequency_resolution, self._validity_threshold
        state_energies = np.array([state.energy for state in dissipator.basis.states])

        def photon_frequency(g: int, p: int, rate: float) -> float:
            """ Frequency of the photon emitted with the element |g><p| e^{-i rate t} (rate in the frame); independent of the
                frame, since the rate carries the frame energies f_g - f_p instead of the transition energy E_p - E_g. """
            return rate - (frame[g] - frame[p]) + (state_energies[p] - state_energies[g])

        dropped_rate, max_secular_ratio = 0., 0.
        scattering_operators, lindblad_operators = [], []
        for channel, unchanged in zip(lindblad_channels, unchanged_lindblad):
            # Scattering p -> q -> g: (reduced g, reduced p, scattering amplitude, photon frequency, total rate in the frame)
            scattering = []
            for g, q, decay_amplitude, rate in channel:                       # decay q -> g
                for p, v, w, D in couplings_with_denominators.get(q, []):     # drive p -> q, <q|H|p> = v e^{-iwt}
                    scattering_amplitude = decay_amplitude * v / D
                    total_rate = rate + w
                    nu = photon_frequency(g, p, total_rate)
                    if nu < 0.:
                        # Excitation by a counter-rotating drive term followed by emission: the Lindblad (rotating-wave)
                        # emission model has no such process (the counter-rotating Kramers-Heisenberg term, emission
                        # before absorption, is outside it), so these paths are dropped and their incoherent rate reported.
                        dropped_rate += abs(scattering_amplitude)**2
                        continue
                    scattering.append((reduced_index[g], reduced_index[p], scattering_amplitude, nu, total_rate))
            for group in _group(scattering, lambda element: element[3], resolution):
                nu, entries = _merge_elements(group)
                matrix = _entries_matrix(entries, n_kept)
                if np.max(np.abs(matrix)) >= SMALLEST_ENERGY_SCALE:
                    matrix.flags.writeable = False
                    scattering_operators.append((matrix, nu))

            unchanged_decay = [(reduced_index[g], reduced_index[e], decay_amplitude, photon_frequency(g, e, rate), rate)
                               for g, e, decay_amplitude, rate in unchanged]
            groups = []  # (norm, photon frequency) of this input operator's effective operators
            for group in _group(scattering + unchanged_decay, lambda element: element[3], resolution):
                nu, entries = _merge_elements(group)
                matrix = _entries_matrix(entries, n_kept)
                if np.max(np.abs(matrix)) < SMALLEST_ENERGY_SCALE:
                    continue
                groups.append((np.linalg.norm(matrix, 2), nu))
                lindblad_operators.append(_lindblad_operator(reduced_basis, nu, entries, reduced_frame, resolution))
            for i, (norm_i, nu_i) in enumerate(groups):
                for norm_j, nu_j in groups[i + 1:]:
                    max_secular_ratio = max(max_secular_ratio, norm_i * norm_j / abs(nu_i - nu_j))
        if max_secular_ratio > validity_threshold:
            warnings.warn(f"Adiabatic elimination: scattering operators at different photon frequencies are kept separate "
                          f"(secular approximation) although ||L_i|| ||L_j|| / |nu_i - nu_j| = {max_secular_ratio:.3g} "
                          f"exceeds validity_threshold {validity_threshold}.", stacklevel=3)
        effective_dissipator = (Dissipator(reduced_basis, lindblad_operators, reduced_frame, dissipator.sparse)
                                if lindblad_operators else None)
        return effective_dissipator, scattering_operators, float(dropped_rate), float(max_secular_ratio)


# ---------------------------------------------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------------------------------------------
def _stored_entries(operator: MultiOperator) -> list[tuple]:
    """ The stored entries of a MultiOperator (or Hamiltonian), (row, column, strength, rate, mod_function), with the rate
        in the operator's frame and sum_entries strength mod_function(t) e^{-i rate t} |row><column| = operator.get_matrix(t)
        (mod_function None for an unmodulated term). The prefactor is included in strength. """
    entries = operator.coo_entries
    mod_functions = [mod_function for _, _, mod_function in operator.terms]
    return [(int(row), int(column), complex(operator.prefactor * strength), float(rate), mod_functions[term])
            for row, column, strength, rate, term
            in zip(entries.rows, entries.columns, entries.strengths, entries.rates, entries.term_indices) if strength != 0]


def _group(items: list, rate_of: Callable, resolution: float, label_of: Callable | None = None) -> list[list]:
    """ Group items whose rates (rate_of(item)) agree within resolution and, if label_of is given, whose labels are the same
        object (e.g. a modulation function). Items are taken in order of rate, and the first (lowest-rate) member of a
        group sets its reference rate. """
    groups = []  # (label, reference rate, members)
    for item in sorted(items, key=rate_of):
        rate = rate_of(item)
        label = label_of(item) if label_of is not None else None
        for group_label, reference, members in groups:
            if group_label is label and abs(rate - reference) <= resolution:
                members.append(item)
                break
        else:
            groups.append((label, rate, [item]))
    return [members for _, _, members in groups]


def _merge_elements(group: list[tuple]) -> tuple[float, dict]:
    """ For a group of (row, column, amplitude, photon frequency, total rate) Lindblad elements: the group's reference photon
        frequency and {(row, column): [summed amplitude, total rate of its first member]}. """
    entries = {}
    for row, column, amplitude, _, rate in group:
        entries.setdefault((row, column), [0., rate])[0] += amplitude
    return group[0][3], entries


def _entries_matrix(entries: dict, size: int) -> np.ndarray:
    matrix = np.zeros((size, size), dtype=complex)
    for (row, column), (amplitude, _) in entries.items():
        matrix[row, column] = amplitude
    return matrix


def _lindblad_operator(reduced_basis: StandardBasis, nu: float, entries: dict, reduced_frame: list[float],
                       resolution: float) -> GeneralOperator:
    """ One Lindblad operator from the merged elements {(row, column): [amplitude, total rate R]} of one photon-frequency
        group nu. The overall phase e^{-i nu t} drops out of the master equation, so each element keeps the time dependence
        e^{-i (R - nu) t} relative to it (in the frame). Diagonal elements are static energy-shift elements; off-diagonal
        elements are couplings with the bare rate that the Dissipator's frame shift turns into R - nu. A GeneralOperator
        is used because the couplings need not share one bare rate. """
    states = reduced_basis.states
    elements = []
    for (row, column), (amplitude, rate) in entries.items():
        if abs(amplitude) < SMALLEST_ENERGY_SCALE:
            continue
        relative_rate = rate - nu
        if row == column:
            if abs(relative_rate) > resolution:
                raise IonSimError(f"Diagonal Lindblad element of {states[row].name} oscillates relative to its photon frequency "
                                  f"({relative_rate} rad/s).")
            elements.append(EnergyShift(row_state=states[row], column_state=states[row], strength=complex(amplitude)))
        else:
            bare = relative_rate - (reduced_frame[row] - reduced_frame[column])
            elements.append(Coupling(row_state=states[row], column_state=states[column], strength=complex(amplitude),
                                     oscillation_rate=bare))
    return GeneralOperator(reduced_basis, elements)


def _cosine(rate: float, phase: float):
    """ cos(rate t - phase), so that 2|a| cos(rate t - arg a) = a e^{-i rate t} + c.c. """
    def modulation(t: float) -> float:
        return np.cos(rate * t - phase)
    return modulation
