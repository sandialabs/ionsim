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

    Input. The Hamiltonian and the Lindblad operators are read from their stored entries (MultiOperator.coo_entries and
    MultiOperator.terms), i.e. exactly as get_matrix() evaluates them:
        H(t) = sum_entries h f(t) exp(-i R t) |r><c|,
    with R the frame-shifted rate and f the modulation of each entry's term.  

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
    not depend on the frame: elements of one group are indistinguishable and added coherently (one effective operator per
    group, each element with its own time dependence); groups at different photon frequencies are distinguishable and kept
    as separate operators. That is the secular approximation, valid when the photon-frequency difference of two groups
    exceeds their scattering amplitudes, ||L_i|| ||L_j|| << |nu_i - nu_j| (checked, see max_secular_ratio).

    Diagonal effective terms that oscillate at a beat rate w, a e^{-iwt} + c.c. (e.g. from two drives of one transition),
    can be replaced by their time average, zero. This neglects phase excursions of size epsilon = 2|a| / w and relative
    corrections of order epsilon^2 (see time_average_oscillating_shifts).

    Counter-rotating drive terms (Lasers with include_counter_rotating=True) are ordinary drive terms here: they
    add their second-order contributions to light shifts and two-photon couplings (Bloch-Siegert-type corrections, e.g.
    -|Omega~|^2 / (4 (omega + omega_0)) per path). Scattering stays at the rotating-wave level: a path excited by a
    counter-rotating term would emit a photon of negative frequency in the Lindblad emission model, so it is dropped (and
    its rate reported). 

    Decay among kept states (e.g. of a kept excited level) is passed through, grouped by photon frequency together with
    the scattering elements of the same input Lindblad operator.

    Validity (checked and reported): |v / D| << 1 for every term, time-averaged oscillating shifts with
    2|a| / w << 1, the secular approximation between photon-frequency groups, CW drives (no modulation functions on P-Q
    couplings), no couplings among eliminated states, and decay from eliminated states only to kept states. The three
    small parameters are compared with one validity_threshold. 

    The eliminated block uses the diagonal of sum_L L^dagger L as its decay rates.
"""

from __future__ import annotations

import warnings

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
    """ Adiabatic elimination of levels from a Hamiltonian (and optionally a spontaneous-emission Dissipator).

        The elimination runs on construction, e.g.
            effective_model = AdiabaticEliminator(hamiltonian, levels_to_eliminate, dissipator)
        and its results are read-only properties:

        effective_hamiltonian: effective Hamiltonian on reduced_basis, in the original frame restricted to the kept states.
        effective_dissipator: effective Dissipator (scattering plus any decay among kept states), or None without a
            dissipator input. To simulate the reduced model, e.g.
                Lindbladian(effective_model.effective_hamiltonian, effective_model.effective_dissipator).evolve_supervector(...)
        reduced_basis: product basis without the eliminated levels.
        kept_states / eliminated_states: states of the original basis; kept_states[i] corresponds to reduced_basis.states[i].
        light_shifts: static diagonal shift of each reduced state induced by the elimination (rad/s), i.e. the AC Stark
            shifts in the bare-state basis (not the eigenvalue shifts of resonantly coupled kept states).
        max_perturbation_ratio: max |v / D| over all eliminated couplings; the expansion parameter.
        time_averaged_oscillating_shifts / kept_oscillating_shifts: (reduced state, amplitude a, rate w, epsilon) for
            diagonal terms a e^{-iwt} + c.c. that were replaced by their time average (zero) or kept as modulated energy
            shifts, with epsilon = 2|a| / w; see time_average_oscillating_shifts.
        dropped_fast_terms: (reduced state, reduced state, amplitude, rate) for terms above rwa_rate_cutoff (upper
            triangle; each term also has its Hermitian conjugate).
        dropped_counter_rotating_scattering_rate: summed |amplitude|^2 (1/s) of scattering paths excited by counter-rotating
            drive terms (negative photon frequency), which are dropped; see the module notes on counter-rotating terms.
        scattering_operators: effective jump-operator matrices on the reduced basis (one per photon-frequency group of
            each input Lindblad operator), each with the photon frequency of its group; used by the scattering-rate methods.
        max_secular_ratio: max ||L_i|| ||L_j|| / |nu_i - nu_j| over the photon-frequency groups of each input Lindblad
            operator; the small parameter of keeping them as separate operators.

        Queries for kept states (a state of reduced_basis, the same state of the full basis, or its index):
            light_shift_of_state, differential_light_shift_between_states, scattering_rate_of_state,
            rayleigh_scattering_rate_of_state, raman_scattering_rate_of_state and elastic_dephasing_rate_between_states.

        The inputs are available as full_hamiltonian, levels_to_eliminate, full_dissipator, validity_threshold,
        time_average_oscillating_shifts and rwa_rate_cutoff; rate_tolerance is the numerical tolerance used for rates.
    """

    def __init__(self, full_hamiltonian: Hamiltonian, levels_to_eliminate: list[EnergyLevel], full_dissipator: Dissipator | None = None,
                 *, validity_threshold: float = 0.1, time_average_oscillating_shifts: bool | None = None, rwa_rate_cutoff: float | None = None):
        """ Adiabatically eliminate levels from a Hamiltonian (and optionally a spontaneous-emission Dissipator).

                - full_hamiltonian: Hamiltonian on a StandardBasis

                - levels_to_eliminate: list of (atomic) levels to eliminate, matched by name in every AtomicStructure DOF of
                    the basis so levels of one atom also select the same levels of identical atoms. Every basis state
                    containing one of them is eliminated.

                - full_dissipator: optional Dissipator on the same basis and frame as the Hamiltonian

                - validity_threshold: the largest accepted value of the small parameters of the approximations:
                    |v / D| of the elimination, epsilon = 2|a| / w of time-averaged oscillating shifts, and the secular
                    ratio ||L_i|| ||L_j|| / |nu_i - nu_j| of separate scattering operators. Warns when one is exceeded;
                    with time_average_oscillating_shifts=None it also decides which oscillating shifts are averaged.

                - time_average_oscillating_shifts: treatment of diagonal effective terms a e^{-iwt} + c.c. at nonzero beat
                    rates w (e.g. from two drives of one transition):
                        None (default): replace a term by its time average (zero) if epsilon = 2|a| / w <= validity_threshold,
                            otherwise keep it as a modulated energy shift;
                        True: replace every such term by its time average (a time-independent effective model when there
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

        # Set and store inputs 
        self._full_hamiltonian = full_hamiltonian
        self._levels_to_eliminate = list(levels_to_eliminate)
        self._full_dissipator = full_dissipator
        self._validity_threshold = validity_threshold
        self._time_average_oscillating_shifts = None if time_average_oscillating_shifts is None else bool(time_average_oscillating_shifts)
        self._rwa_rate_cutoff = rwa_rate_cutoff

        # Run the numerical elimination routine 
        self._partition_basis()
        self._set_rate_tolerance()
        self._read_hamiltonian()
        self._read_dissipator()
        self._check_validity()
        self._build_effective_hamiltonian()
        self._build_effective_dissipator()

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
        return self._validity_threshold

    @property
    def time_average_oscillating_shifts(self) -> bool | None:
        return self._time_average_oscillating_shifts

    @property
    def rate_tolerance(self) -> float:
        """ Numerical tolerance (rad/s) below which rates are equal: config.RELATIVE_FREQUENCY_RESOLUTION times the largest
            frequency of the problem. """
        return self._rate_tolerance

    @property
    def rwa_rate_cutoff(self) -> float | None:
        return self._rwa_rate_cutoff

    # ---- Results ----
    @property
    def effective_hamiltonian(self) -> Hamiltonian:
        """ Effective Hamiltonian on reduced_basis, in the original frame restricted to the kept states. """
        return self._effective_hamiltonian

    @property
    def effective_dissipator(self) -> Dissipator | None:
        """ Effective Dissipator (scattering plus any decay among kept states), or None without a dissipator input. """
        return self._effective_dissipator

    @property
    def reduced_basis(self) -> StandardBasis:
        """ Product basis without the eliminated levels. """
        return self._reduced_basis

    @property
    def kept_states(self) -> list[EnergyEigenstate]:
        """ States of the original basis that are kept; kept_states[i] corresponds to reduced_basis.states[i]. """
        return [self._basis.states[i] for i in self._P_in_reduced_order]

    @property
    def eliminated_states(self) -> list[EnergyEigenstate]:
        """ States of the original basis that are eliminated. """
        return [self._basis.states[i] for i in self._Q]

    @property
    def light_shifts(self) -> np.ndarray:
        """ Static diagonal shift (rad/s) of each reduced state induced by the elimination (read-only array). """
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
        """ (reduced state, reduced state, amplitude, rate) for terms dropped above rwa_rate_cutoff (upper triangle). """
        return list(self._dropped_fast_terms)

    @property
    def dropped_counter_rotating_scattering_rate(self) -> float:
        """ Summed |amplitude|^2 (1/s) of dropped scattering paths excited by counter-rotating drive terms. """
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
        n_kept = len(self._P)
        if isinstance(state, (int, np.integer)):
            if not 0 <= state < n_kept:
                raise IonSimError(f"State index {state} is out of range for the reduced basis of {n_kept} states.")
            return int(state)
        for index, reduced_state in enumerate(self._reduced_basis.states):
            if reduced_state is state:
                return index
        for index, full_index in enumerate(self._P_in_reduced_order):  # kept_states[i] is reduced_basis.states[i]
            if self._basis.states[full_index] is state:
                return index
        if any(self._basis.states[q] is state for q in self._Q):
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

    # ---- Steps of the elimination, run in order by __init__ ----
    def _partition_basis(self):
        """ Split the basis into kept states P and eliminated states Q, and build the reduced basis. """
        basis = self._basis = self._full_hamiltonian.basis
        eliminated_levels = _match_levels(basis, self._levels_to_eliminate)
        eliminated_ids = {id(level) for level in eliminated_levels}
        self._Q = [i for i, state in enumerate(basis.states) if any(id(c) in eliminated_ids for c in state.components)]
        self._Q_set = set(self._Q)
        self._P = [i for i in range(len(basis.states)) if i not in self._Q_set]
        self._P_set = set(self._P)
        if not self._P:
            raise IonSimError("Eliminating these levels leaves no states in the reduced basis.")
        self._reduced_basis = basis.build_subspace_basis_from_levels_to_project(eliminated_levels)
        self._reduced_index = _reduced_index_map(basis, self._reduced_basis, self._P)
        self._P_in_reduced_order = sorted(self._P, key=lambda i: self._reduced_index[i])
        self._frame = np.asarray(self._full_hamiltonian.rotating_frame_energies, dtype=float)
        self._reduced_frame = [float(self._frame[i]) for i in self._P_in_reduced_order]

    def _set_rate_tolerance(self):
        """ Rates closer than config.RELATIVE_FREQUENCY_RESOLUTION times the largest frequency of the problem (state and
            frame energies, and the rates of the stored entries of the Hamiltonian and the Lindblad operators) are equal. """
        scales = [np.max(np.abs([state.energy for state in self._basis.states])), np.max(np.abs(self._frame)),
                  np.max(np.abs(self._full_hamiltonian.coo_entries.rates), initial=0.)]
        if self._full_dissipator is not None:
            scales += [np.max(np.abs(operator.coo_entries.rates), initial=0.) for operator in self._full_dissipator.lindblad_operators]
        self._rate_tolerance = RELATIVE_FREQUENCY_RESOLUTION * max(max(scales), SMALLEST_ENERGY_SCALE)

    def _read_hamiltonian(self):
        """ Sort the Hamiltonian's stored entries into energies, pass-through terms among kept states, and directed
            P -> Q terms <q|H|p> = v e^{-iwt}. """
        basis, reduced_index, Q_set, P_set = self._basis, self._reduced_index, self._Q_set, self._P_set
        static_diagonal = np.zeros(len(basis.states), dtype=complex)
        self._modulated_diagonals = {}    # id(f) -> (f, diagonal vector), modulated energy shifts of kept states
        self._passthrough_couplings = []  # (a, b, h, frame-shifted rate, f) with a < b reduced indices (the Hamiltonian adds h.c.)
        self._directed = {q: [] for q in self._Q}  # q -> list of (p, v, w): <q|H|p> = v e^{-iwt}
        for r, c, h, R, f in _stored_entries(self._full_hamiltonian):
            if r == c:
                if abs(R) > SMALLEST_ENERGY_SCALE:
                    raise IonSimError(f"Diagonal Hamiltonian entry of {basis.states[r].name} oscillates at rate {R}; expected "
                                      f"a static or modulated energy shift.")
                if f is None:
                    static_diagonal[r] += h
                elif r in Q_set:
                    raise NotImplementedError("Modulated energy shifts of eliminated states are not supported (CW only).")
                else:
                    self._modulated_diagonals.setdefault(id(f), (f, np.zeros(len(self._P), dtype=complex)))[1][reduced_index[r]] += h
            elif r in P_set and c in P_set:
                a, b = reduced_index[r], reduced_index[c]
                if a < b:   # the entry at (b, a) is its Hermitian conjugate
                    self._passthrough_couplings.append((a, b, h, R, f))
            elif r in Q_set and c in Q_set:
                raise NotImplementedError(f"Couplings among eliminated states ({basis.states[r].name} <-> {basis.states[c].name}) "
                                          f"are not supported; this needs the resolvent of the eliminated block.")
            else:
                if f is not None:
                    raise NotImplementedError("Modulated couplings to eliminated states are not supported (CW drives only).")
                if r in Q_set:  # <q|H|p> = h e^{-iRt}; the entry <p|H|q> is its Hermitian conjugate
                    self._directed[r].append((c, h, R))
        self._energies = np.real(static_diagonal)

    def _read_dissipator(self):
        """ Decay rates of eliminated states, scattering channels (Q -> P) and pass-through decay (P -> P). """
        basis, Q_set, P_set = self._basis, self._Q_set, self._P_set
        self._gammas = np.zeros(len(basis.states))
        self._lindblad_channels = []     # per Lindblad operator: list of (g, q, lambda, r) with q eliminated, g kept
        self._passthrough_lindblad = []  # per Lindblad operator: list of (g, e, lambda, r) with g, e kept
        if self._full_dissipator is None:
            return
        _check_dissipator(self._full_hamiltonian, self._full_dissipator)
        for elements in _lindblad_elements(self._full_dissipator):
            channel, passthrough = [], []
            for g, e, lam, r in elements:
                self._gammas[e] += abs(lam)**2
                if e in Q_set and g in P_set:
                    channel.append((g, e, lam, r))
                elif e in Q_set and g in Q_set:
                    if g != e:
                        raise NotImplementedError(f"Decay among eliminated states ({basis.states[e].name} -> "
                                                  f"{basis.states[g].name}) is not supported.")
                elif e in P_set and g in Q_set:
                    raise NotImplementedError(f"Decay from a kept state into an eliminated state ({basis.states[e].name} -> "
                                              f"{basis.states[g].name}) is not supported.")
                else:
                    passthrough.append((g, e, lam, r))
            self._lindblad_channels.append(channel)
            self._passthrough_lindblad.append(passthrough)
        _warn_on_offdiagonal_decay(self._full_dissipator, self._Q)

    def _denominator(self, p: int, w: float, q: int) -> complex:
        """ D(p, q) = E_p + w - E_q + i Gamma_q / 2 for the term of rate w from p to q. """
        return self._energies[p] + w - self._energies[q] + 0.5j * self._gammas[q]

    def _check_validity(self):
        """ No resonant couplings; warn if max |v / D| exceeds validity_threshold. """
        max_ratio = 0.
        for q, terms in self._directed.items():
            for p, v, w in terms:
                D = self._denominator(p, w, q)
                if abs(D) <= SMALLEST_ENERGY_SCALE:
                    raise IonSimError(f"Coupling {self._basis.states[p].name} -> {self._basis.states[q].name} is resonant "
                                      f"(denominator {D}); the state cannot be adiabatically eliminated.")
                max_ratio = max(max_ratio, abs(v / D))
        self._max_perturbation_ratio = float(max_ratio)
        if max_ratio > self._validity_threshold:
            warnings.warn(f"Adiabatic elimination: max |coupling / detuning| = {max_ratio:.3g} exceeds validity_threshold "
                          f"{self._validity_threshold}; second-order results may be inaccurate.", stacklevel=3)

    def _build_effective_hamiltonian(self):
        """ Pass-through terms among kept states plus the second-order terms through eliminated states. """
        reduced_basis, reduced_states, reduced_frame = self._reduced_basis, self._reduced_basis.states, self._reduced_frame
        reduced_index, tolerance, n_kept = self._reduced_index, self._rate_tolerance, len(self._P)
        output_operators = []

        # Static energy shifts of kept states (the reduced Hamiltonian adds its own H0) and modulated ones.
        H0_diagonal = np.real(np.asarray(self._full_hamiltonian.H0_H0Shifts_Hints_and_rates[0].diagonal()).ravel())
        static_shifts = (self._energies - H0_diagonal)[self._P_in_reduced_order]
        if np.any(np.abs(static_shifts) > SMALLEST_ENERGY_SCALE):
            output_operators.append(EnergyShiftOperator.from_vector(reduced_basis, static_shifts))
        for f, diagonal in self._modulated_diagonals.values():
            if np.any(np.abs(diagonal) > SMALLEST_ENERGY_SCALE):
                output_operators.append(EnergyShiftOperator.from_vector(reduced_basis, np.real(diagonal), modulation_function=f))

        # Pass-through P-P couplings: one CouplingOperator per (modulation, bare rate), as a CouplingOperator has one rate.
        for f, bare, elements in _group_couplings(self._passthrough_couplings, reduced_frame, tolerance):
            couplings = [Coupling(row_state=reduced_states[a], column_state=reduced_states[b], strength=h, oscillation_rate=bare)
                         for (a, b), h in elements.items() if abs(h) >= SMALLEST_ENERGY_SCALE]
            if couplings:
                output_operators.append(CouplingOperator(reduced_basis, couplings, f))

        # Second-order terms, (p, p') with p <= p' -> list of (amplitude, rate).
        raw_terms = {}
        for q, terms in self._directed.items():
            for p_l, v_l, w_l in terms:            # bra side: <p_l| V^dagger |q>
                for p_k, v_k, w_k in terms:        # ket side: <q| V |p_k>
                    a, b = reduced_index[p_l], reduced_index[p_k]
                    if a > b:
                        continue  # the conjugate (p_k, p_l) term is generated by the swapped pair
                    amplitude = 0.5 * np.conj(v_l) * v_k * (1. / self._denominator(p_k, w_k, q)
                                                            + 1. / np.conj(self._denominator(p_l, w_l, q)))
                    raw_terms.setdefault((a, b), []).append((amplitude, w_k - w_l))

        light_shifts = np.zeros(n_kept)
        self._time_averaged_oscillating_shifts, self._kept_oscillating_shifts, self._dropped_fast_terms = [], [], []
        off_diagonal = []  # (a, b, amplitude, total rate)
        for (a, b), terms in raw_terms.items():
            for amplitude, rate in _group_by_rate(terms, tolerance):
                if abs(amplitude) < SMALLEST_ENERGY_SCALE:
                    continue
                if self._rwa_rate_cutoff is not None and abs(rate) > self._rwa_rate_cutoff:
                    if a != b or rate > 0.:  # report each diagonal c.c. pair once
                        self._dropped_fast_terms.append((reduced_states[a], reduced_states[b], amplitude, rate))
                    continue
                if a != b:
                    off_diagonal.append((a, b, amplitude, rate))
                elif _is_zero_rate(rate, tolerance):
                    light_shifts[a] += np.real(amplitude)
                elif rate > 0.:  # the term at -rate is its complex conjugate
                    epsilon = 2. * abs(amplitude) / rate  # phase excursion neglected by time-averaging
                    average = (epsilon <= self._validity_threshold if self._time_average_oscillating_shifts is None
                               else self._time_average_oscillating_shifts)
                    if average:
                        self._time_averaged_oscillating_shifts.append((reduced_states[a], amplitude, rate, epsilon))
                    else:
                        self._kept_oscillating_shifts.append((reduced_states[a], amplitude, rate, epsilon))
                        vector = np.zeros(n_kept)
                        vector[a] = 2. * abs(amplitude)
                        output_operators.append(EnergyShiftOperator.from_vector(
                            reduced_basis, vector, modulation_function=_cosine(rate, np.angle(amplitude))))

        large = [term for term in self._time_averaged_oscillating_shifts if term[3] > self._validity_threshold]
        if large:
            worst = max(large, key=lambda term: term[3])
            warnings.warn(f"Adiabatic elimination: {len(large)} time-averaged oscillating shift(s) have 2|a| / w above "
                          f"validity_threshold {self._validity_threshold} (largest {worst[3]:.3g}, {worst[0].name} at "
                          f"w = {worst[2]:.4g} rad/s); time_average_oscillating_shifts=None or False keeps them.", stacklevel=3)

        if np.any(np.abs(light_shifts) > SMALLEST_ENERGY_SCALE):
            output_operators.append(EnergyShiftOperator.from_vector(reduced_basis, light_shifts))
        light_shifts.flags.writeable = False
        self._light_shifts = light_shifts

        # One CouplingOperator per bare oscillation rate (a CouplingOperator has a single rate).
        by_bare_rate = []
        for a, b, amplitude, rate in off_diagonal:
            bare = rate - (reduced_frame[a] - reduced_frame[b])
            for group in by_bare_rate:
                if _rates_equal(group[0], bare, tolerance):
                    group[1].append((a, b, amplitude))
                    break
            else:
                by_bare_rate.append((bare, [(a, b, amplitude)]))
        for bare, elements in by_bare_rate:
            couplings = [Coupling(row_state=reduced_states[a], column_state=reduced_states[b], strength=amplitude,
                                  oscillation_rate=bare) for a, b, amplitude in elements]
            output_operators.append(CouplingOperator(reduced_basis, couplings))

        self._effective_hamiltonian = Hamiltonian(reduced_basis, output_operators, reduced_frame, self._full_hamiltonian.sparse)

    def _build_effective_dissipator(self):
        """ Effective Lindblad operators. The elements of each input Lindblad operator, scattering through eliminated states
            and pass-through decay among kept states, are grouped by the (frame-independent) frequency of the emitted photon:
            one operator per group, each element with its own time dependence, and the secular approximation between groups. """
        self._effective_dissipator = None
        self._scattering_operators = []
        self._dropped_counter_rotating_scattering_rate = 0.
        self._max_secular_ratio = 0.
        if self._full_dissipator is None:
            return
        reduced_basis, reduced_index, reduced_frame = self._reduced_basis, self._reduced_index, self._reduced_frame
        tolerance, frame, n_kept = self._rate_tolerance, self._frame, len(self._P)
        state_energies = np.array([state.energy for state in self._basis.states])

        def photon_frequency(g: int, p: int, rate: float) -> float:
            """ Frequency of the photon emitted with the element |g><p| e^{-i rate t} (rate in the frame); independent of the
                frame, since the rate carries the frame energies f_g - f_p instead of the transition energy E_p - E_g. """
            return rate - (frame[g] - frame[p]) + (state_energies[p] - state_energies[g])

        dropped_rate = 0.
        lindblad_operators = []
        for channel, passthrough in zip(self._lindblad_channels, self._passthrough_lindblad):
            scattering = []  # (g, p) reduced indices, amplitude, photon frequency, total rate in the frame
            for g, q, lam, r in channel:
                for p, v, w in self._directed.get(q, []):
                    amplitude = lam * v / self._denominator(p, w, q)
                    nu = photon_frequency(g, p, r + w)
                    if nu < 0.:
                        # Excitation by a counter-rotating drive term followed by emission: the Lindblad (rotating-wave)
                        # emission model has no such process (the counter-rotating Kramers-Heisenberg term, emission
                        # before absorption, is outside it), so these paths are dropped and their incoherent rate reported.
                        dropped_rate += abs(amplitude)**2
                        continue
                    scattering.append((reduced_index[g], reduced_index[p], amplitude, nu, r + w))
            for group in _group_elements_by_rate(scattering, tolerance):
                matrix, nu = _group_matrix(group, n_kept)
                if np.max(np.abs(matrix)) >= SMALLEST_ENERGY_SCALE:
                    matrix.flags.writeable = False
                    self._scattering_operators.append((matrix, nu))

            kept = [(reduced_index[g], reduced_index[e], lam, photon_frequency(g, e, r), r) for g, e, lam, r in passthrough]
            groups = []  # (norm, photon frequency) of this input operator's effective operators
            for group in _group_elements_by_rate(scattering + kept, tolerance):
                matrix, nu = _group_matrix(group, n_kept)
                if np.max(np.abs(matrix)) < SMALLEST_ENERGY_SCALE:
                    continue
                groups.append((np.linalg.norm(matrix, 2), nu))
                lindblad_operators.append(_lindblad_operator(reduced_basis, group, reduced_frame, tolerance))
            for i, (norm_i, nu_i) in enumerate(groups):
                for norm_j, nu_j in groups[i + 1:]:
                    self._max_secular_ratio = max(self._max_secular_ratio, norm_i * norm_j / abs(nu_i - nu_j))
        self._dropped_counter_rotating_scattering_rate = float(dropped_rate)
        self._max_secular_ratio = float(self._max_secular_ratio)
        if self._max_secular_ratio > self._validity_threshold:
            warnings.warn(f"Adiabatic elimination: scattering operators at different photon frequencies are kept separate "
                          f"(secular approximation) although ||L_i|| ||L_j|| / |nu_i - nu_j| = {self._max_secular_ratio:.3g} "
                          f"exceeds validity_threshold {self._validity_threshold}.", stacklevel=3)
        if lindblad_operators:
            self._effective_dissipator = Dissipator(reduced_basis, lindblad_operators, reduced_frame, self._full_dissipator.sparse)


# ---------------------------------------------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------------------------------------------
def _match_levels(basis: StandardBasis, levels: list[EnergyLevel]) -> list[EnergyLevel]:
    """ The levels of every AtomicStructure DOF whose names match the requested levels. """
    if not levels:
        raise IonSimError("Specify at least one level to eliminate.")
    names = {level.name for level in levels}
    matched, found = [], set()
    for dof in basis.degrees_of_freedom:
        if not isinstance(dof, AtomicStructure):
            continue
        for level in dof.energy_levels:
            if level.name in names:
                matched.append(level)
                found.add(level.name)
    missing = sorted(names - found)
    if missing:
        raise IonSimError(f"Levels {missing} are not in any AtomicStructure degree of freedom of the basis.")
    return matched


def _reduced_index_map(basis: StandardBasis, reduced_basis: StandardBasis, P: list[int]) -> dict[int, int]:
    """ Map from kept-state indices of the full basis to indices of the reduced basis, matched by components. """
    if len(reduced_basis.states) != len(P):
        raise IonSimError("The reduced basis must be the product basis of the kept levels; eliminating these levels does "
                          "not leave a product basis.")
    lookup = {tuple(id(c) for c in state.components): index for index, state in enumerate(reduced_basis.states)}
    index_map = {}
    for i in P:
        key = tuple(id(c) for c in basis.states[i].components)
        if key not in lookup:
            raise IonSimError(f"Kept state {basis.states[i].name} is not in the reduced basis.")
        index_map[i] = lookup[key]
    return index_map


def _check_dissipator(hamiltonian: Hamiltonian, dissipator: Dissipator):
    if dissipator.basis is not hamiltonian.basis:
        if len(dissipator.basis.states) != len(hamiltonian.basis.states) or any(
                a is not b for a, b in zip(dissipator.basis.states, hamiltonian.basis.states)):
            raise IonSimError("The dissipator must be built on the same basis as the Hamiltonian.")
    if not np.allclose(dissipator.rotating_frame_energies, hamiltonian.rotating_frame_energies, rtol=0., atol=SMALLEST_ENERGY_SCALE):
        raise IonSimError("The dissipator and the Hamiltonian must use the same rotating_frame_energies.")


def _stored_entries(operator: MultiOperator) -> list[tuple]:
    """ The stored entries of a MultiOperator (or Hamiltonian), (row, column, value, frame-shifted rate, modulation), with
        sum_entries value f(t) e^{-i rate t} |row><column| = operator.get_matrix(t). The prefactor is included in value. """
    entries = operator.coo_entries
    modulations = [f for _, _, f in operator.terms]
    return [(int(row), int(column), complex(operator.prefactor * value), float(rate), modulations[term])
            for row, column, value, rate, term
            in zip(entries.rows, entries.columns, entries.strengths, entries.rates, entries.term_indices) if value != 0]


def _lindblad_elements(dissipator: Dissipator) -> list[list[tuple]]:
    """ For each Lindblad operator (Dissipator.lindblad_operators), its stored entries (row g, column e, value,
        frame-shifted rate); diagonal entries have rate 0. """
    all_elements = []
    for operator in dissipator.lindblad_operators:
        elements = []
        for g, e, value, rate, f in _stored_entries(operator):
            if f is not None:
                raise NotImplementedError("Modulated Lindblad operators are not supported.")
            elements.append((g, e, value, rate))
        all_elements.append(elements)
    return all_elements


def _warn_on_offdiagonal_decay(dissipator: Dissipator, Q: list[int]):
    """ The eliminated block uses only the diagonal of sum_L L^dagger L; warn if its off-diagonal part is significant. """
    if len(Q) < 2:
        return
    total = np.zeros((len(Q), len(Q)), dtype=complex)
    for operator in dissipator.lindblad_operators:
        matrix = operator.get_matrix(0.)
        matrix = (matrix.toarray() if hasattr(matrix, 'toarray') else np.asarray(matrix))[:, Q]
        total += matrix.conj().T @ matrix
    diagonal = np.max(np.abs(np.diag(total))) if total.size else 0.
    off_diagonal = np.max(np.abs(total - np.diag(np.diag(total))))
    if diagonal > 0. and off_diagonal > 1e-6 * diagonal:
        warnings.warn(f"Adiabatic elimination: sum L^dagger L has off-diagonal elements among eliminated states "
                      f"({off_diagonal / diagonal:.2g} of the largest decay rate), e.g. from an incomplete set of ground "
                      f"levels; only its diagonal is used.", stacklevel=4)


def _rates_equal(a: float, b: float, tolerance: float) -> bool:
    return abs(a - b) <= tolerance


def _is_zero_rate(rate: float, tolerance: float) -> bool:
    return abs(rate) <= tolerance


def _group_by_rate(terms: list[tuple[complex, float]], tolerance: float) -> list[tuple[complex, float]]:
    """ Sum amplitudes of terms with equal rates (within tolerance); the rate of a group is its first member's. """
    groups = []
    for amplitude, rate in sorted(terms, key=lambda term: term[1]):
        if groups and _rates_equal(groups[-1][1], rate, tolerance):
            groups[-1][0] += amplitude
        else:
            groups.append([amplitude, rate])
    return [(amplitude, rate) for amplitude, rate in groups]


def _group_elements_by_rate(elements: list[tuple], tolerance: float) -> list[list[tuple]]:
    """ Group (row, column, amplitude, key, ...) elements with equal keys (element[3], e.g. a photon frequency) within
        tolerance. Equal (row, column) entries are summed; each merged element takes the group's reference key and keeps
        the remaining fields of its first member. """
    groups = []
    for element in sorted(elements, key=lambda element: element[3]):
        if groups and _rates_equal(groups[-1][0][3], element[3], tolerance):
            groups[-1].append(element)
        else:
            groups.append([element])
    merged = []
    for group in groups:
        summed, rest = {}, {}
        for row, column, amplitude, _, *fields in group:
            summed[(row, column)] = summed.get((row, column), 0.) + amplitude
            rest.setdefault((row, column), fields)
        reference = group[0][3]
        merged.append([(row, column, amplitude, reference, *rest[(row, column)]) for (row, column), amplitude in summed.items()])
    return merged


def _group_couplings(couplings: list[tuple], reduced_frame: list[float], tolerance: float) -> list[tuple]:
    """ Group (a, b, strength, frame-shifted rate, modulation) couplings by modulation (by identity) and bare rate
        (rate - (f_a - f_b), within tolerance), summing equal (a, b). Returns [(modulation, bare rate, {(a, b): strength})]. """
    groups = []
    for a, b, h, rate, f in couplings:
        bare = rate - (reduced_frame[a] - reduced_frame[b])
        for group in groups:
            if group[0] is f and _rates_equal(group[1], bare, tolerance):
                group[2][(a, b)] = group[2].get((a, b), 0.) + h
                break
        else:
            groups.append((f, bare, {(a, b): h}))
    return groups


def _group_matrix(group: list[tuple], size: int) -> tuple[np.ndarray, float]:
    matrix = np.zeros((size, size), dtype=complex)
    for row, column, amplitude, *_ in group:
        matrix[row, column] += amplitude
    return matrix, group[0][3]


def _lindblad_operator(reduced_basis: StandardBasis, group: list[tuple], reduced_frame: list[float], tolerance: float) -> GeneralOperator:
    """ One Lindblad operator from the (row, column, amplitude, photon frequency nu, total rate R) elements of one
        photon-frequency group. The overall phase e^{-i nu t} drops out of the master equation, so each element keeps
        the time dependence e^{-i (R - nu) t} relative to it (in the frame). Diagonal elements are static energy-shift
        elements; off-diagonal elements are couplings with the bare rate that the Dissipator's frame shift turns into
        R - nu. A GeneralOperator is used because the couplings need not share one bare rate. """
    states = reduced_basis.states
    elements = []
    for row, column, amplitude, nu, rate in group:
        if abs(amplitude) < SMALLEST_ENERGY_SCALE:
            continue
        relative_rate = rate - nu
        if row == column:
            if abs(relative_rate) > tolerance:
                raise IonSimError(f"Diagonal Lindblad element of {states[row].name} oscillates relative to its photon frequency "
                                  f"({relative_rate} rad/s).")
            elements.append(EnergyShift(row_state=states[row], column_state=states[row], strength=complex(amplitude)))
        else:
            bare = relative_rate - (reduced_frame[row] - reduced_frame[column])
            elements.append(Coupling(row_state=states[row], column_state=states[column], strength=complex(amplitude), oscillation_rate=bare))
    return GeneralOperator(reduced_basis, elements)


def _cosine(rate: float, phase: float):
    """ cos(rate t - phase), so that 2|a| cos(rate t - arg a) = a e^{-i rate t} + c.c. """
    def modulation(t: float) -> float:
        return np.cos(rate * t - phase)
    return modulation
