#***************************************************************************************************
# Copyright 2026 National Technology & Engineering Solutions of Sandia, LLC (NTESS).
# Under the terms of Contract DE-NA0003525 with NTESS, the U.S. Government retains certain rights
# in this software.
# Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except
# in compliance with the License. You may obtain a copy of the License at
# http://www.apache.org/licenses/LICENSE-2.0 or in the LICENSE.md file in the root IonSim directory.
#***************************************************************************************************

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from fractions import Fraction
import numpy as np
import sympy 
from sympy.physics.wigner import wigner_3j, clebsch_gordan, wigner_6j 
from scipy import constants as const
import re

from ionsim.ionsim_error import IonSimError
from ionsim.energy_level import EnergyLevel
from ionsim.custom_types import Vector

term_symbol_matcher = re.compile(r"^([0-9]+ )?[SPDF]?[0-9/\[\]]*$")
def check_n_from_term_symbol(term_symbol: str, n_expected: int):
    """ Checks whether a term symbol violates internal consistency """ 
    m = term_symbol_matcher.match(term_symbol)
    # The regex must match, and then if there is a principal quantum number in front it must match expectation
    if not m:
        raise IonSimError(f"Term symbols consist of an optional principal quantum number separated from the electronic manifold part of the term symbol by a space, got {term_symbol}.")
    if m.groups()[0] is not None and int(m.groups()[0]) != n_expected:
        raise IonSimError(f"Term symbol is inconsistent with principal quantum number specification. Term symbol gave {m.groups()[0]}, expected {n_expected}.")

class EigenBasis(Enum):
    """Angular-momentum labels used to specify an atomic angular momentum eigenstate (not the Hilbert-space basis of StandardBasis)."""
    FINE = '|J, mJ>'         # nuclear spin zero
    HYPERFINE = '|F, mF>'    # low field
    UNCOUPLED = '|mJ, mI>'   # high field (Back-Goudsmit)


@dataclass(frozen=True, eq=False)
class AtomicInternalEnergyLevel(EnergyLevel):
    """An internal energy level of an atom, i.e., an energy eigenstate of the electronic and nuclear degrees of freedom.

        eigenstate_components: an eigenstate's mI, mJ components, allowing for mixtures at intermediate magnetic fields. 
            At intermediate magnetic fields, the level name is label only and has mixed character, which is captured by these components.  
            - None: the level is the pure state given by its quantum numbers. 
    """
    n: float 
    j: float
    term_symbol: str
    fine_energy: float 
    hyperfine_A: float
    alias: str | None = field(default=None, kw_only=True)
    eigenstate_components: tuple[tuple[float, float, float], ...] | None = field(default=None, kw_only=True, repr=False)

    def __post_init__(self):
        check_n_from_term_symbol(self.term_symbol, self.n)

    @property
    @abstractmethod
    def coupling_scheme(self):
        """The coupling scheme for the electronic orbital and spin angular momenta."""

    @property
    def parity(self) -> int | None:
        """ Parity (+1 or -1) of the level, or None if it is not known (e.g. j1l2-coupled levels).

            LS-coupled level classes return (-1)^L, the configuration parity (-1)^(sum of electron l) for one
            valence electron and for configurations such as sp and sd, which covers the current species configs. It is not
            general (e.g. p^2 3P has L = 1 but even parity); DissipatorSpontaneousEmission accepts multipole_orders for such levels.
        """
        return None

    @property
    def hyperfine_energy_shift(self):
        """The energy shift of the level from the hyperfine interaction."""
        return self.hyperfine_A/2 * (
            + self.f * (self.f + 1)
            - self.j * (self.j + 1)
            - self.i * (self.i + 1)
        )

    @property
    def bare_energy(self): 
        """The field-free energy of the hyperfine-structure level."""
        if self.i == 0:
            return self.fine_energy
        else:
            return self.fine_energy + self.hyperfine_energy_shift

    @property
    def energy(self):
        # Total energy: bare energy + external shifts (e.g. Zeeman, light shifts)
        return self.bare_energy + self.external_energy_shift

@dataclass(frozen=True, eq=False)
class SinkLevel(EnergyLevel):
    """ Auxiliary level that collects population decaying to states outside the simulated levels.

        It has no internal structure and no coherent couplings; it only receives spontaneous emission
        (DissipatorSpontaneousEmission with decay_to_sink=True). Its energy only sets a phase and does not affect the dynamics.
    """
    energy: float = 0.
    name: str = 'sink'
    term_symbol: str = 'sink'  # lets code that filters levels by term symbol skip the sink without special-casing it
    alias: str | None = field(default='sink', kw_only=True)


@dataclass(frozen=True, eq=False)
class LSFineLevel(AtomicInternalEnergyLevel): 
    """A fine-structure energy level of an atom."""
    l: float
    s: float
    mj: float
    external_energy_shift : float = 0. # Energy shift from external fields, such as time-independent Zeeman or Stark shifts.
    lifetime: float | None=None 
    branching_ratios: dict[str, float] | None=None 
    reduced_dipole_matrix_elements: dict[str, float] | None = None
    reduced_quadrupole_matrix_elements: dict[str, float] | None = None
    hyperfine_B: float | None=None

    def __post_init__(self):
        super().__post_init__()

    @property
    def i(self):
        return 0

    @property
    def coupling_scheme(self):
        """The coupling scheme for the electronic orbital and spin angular momenta."""
        return 'ls'

    @property
    def parity(self) -> int:
        """Parity (-1)^L of the LS-coupled level (see AtomicInternalEnergyLevel.parity)."""
        return (-1)**int(round(self.l))

    @property
    def name(self):
        """A unique name for the fine-structure level."""
        return ','.join([self.term_symbol, str(Fraction(self.mj))])
 
@dataclass(frozen=True, eq=False)
class LSHyperfineLevel(AtomicInternalEnergyLevel): 
    """A hyperfine-structure energy level of an atom."""
    l: float
    s: float
    i: float
    f: float
    mf: float
    external_energy_shift: float = 0.
    lifetime: float | None=None 
    branching_ratios: dict[str, float] | None=None 
    reduced_dipole_matrix_elements: dict[str, float] | None = None
    reduced_quadrupole_matrix_elements: dict[str, float] | None = None
    hyperfine_B: float | None=None

    def __post_init__(self):
        super().__post_init__()

    @property
    def coupling_scheme(self):
        """The coupling scheme for the electronic orbital and spin angular momenta."""
        return 'ls'

    @property
    def parity(self) -> int:
        """Parity (-1)^L of the LS-coupled level (see AtomicInternalEnergyLevel.parity)."""
        return (-1)**int(round(self.l))

    @property
    def name(self):
        """A unique name for the hyperfine-structure level."""
        return ','.join([self.term_symbol, str(Fraction(self.f)), str(Fraction(self.mf))])


@dataclass(frozen=True, eq=False)
class LSBackGoudsmitLevel(AtomicInternalEnergyLevel): 
    """An energy level of an atom at strong magnetic field such that F no longer a good quantum number, described by mJ, mI quantum numbers."""
    l: float
    s: float
    i: float
    mj: float
    mi: float
    external_energy_shift: float = 0.
    lifetime: float | None=None 
    branching_ratios: dict[str, float] | None=None 
    reduced_dipole_matrix_elements: dict[str, float] | None = None
    reduced_quadrupole_matrix_elements: dict[str, float] | None = None
    hyperfine_B: float | None=None

    def __post_init__(self):
        super().__post_init__()

    @property
    def coupling_scheme(self):
        """The coupling scheme for the electronic orbital and spin angular momenta."""
        return 'ls' 

    @property
    def parity(self) -> int:
        """Parity (-1)^L of the LS-coupled level (see AtomicInternalEnergyLevel.parity)."""
        return (-1)**int(round(self.l))

    @property
    def name(self):
        """A unique name for the uncoupled (mJ, mI) level."""
        return ','.join([self.term_symbol, str(Fraction(self.mj)), str(Fraction(self.mi))])

    @property
    def hyperfine_energy_shift(self):
        """The energy shift of the level from the hyperfine interaction."""
        return self.mj * self.mi * self.hyperfine_A 

    @property
    def bare_energy(self): 
        """The field-free energy of the level. Hyperfine shift is included in the external energy shift."""
        return self.fine_energy

    @property
    def energy(self):
        # Total energy: bare energy + external shifts (e.g. Zeeman, light shifts)
        return self.bare_energy + self.external_energy_shift

@dataclass(frozen=True, eq=False)
class LSPaschenBackLevel(AtomicInternalEnergyLevel): 
    """An energy level of an atom at very strong magnetic field such that J is no longer a good quantum number, 
        described by mS, mL, mI quantum numbers."""
    l: float
    s: float
    i: float
    mi: float
    ml: float
    ms: float
    external_energy_shift: float = 0.
    lifetime: float | None=None 
    branching_ratios: dict[str, float] | None=None 
    reduced_dipole_matrix_elements: dict[str, float] | None = None
    reduced_quadrupole_matrix_elements: dict[str, float] | None = None
    hyperfine_B: float | None=None

    def __post_init__(self):
        super().__post_init__()

    @property
    def coupling_scheme(self):
        """The coupling scheme for the electronic orbital and spin angular momenta."""
        return None 

    @property
    def parity(self) -> int:
        """Parity (-1)^L of the LS-coupled level (see AtomicInternalEnergyLevel.parity)."""
        return (-1)**int(round(self.l))

    @property
    def name(self):
        """A unique name for the hyperfine-structure level."""
        return ','.join([self.term_symbol, str(Fraction(self.mi)), str(Fraction(self.ml)), str(Fraction(self.ms))])

    @property
    def hyperfine_energy_shift(self):
        """The energy shift of the level from the hyperfine interaction."""
        raise NotImplementedError(f"Not supported currently, requiring hyperfine A coefficients for mL, mS.")
        return (self.ml + self.ms) * self.mi * self.hyperfine_A 

    @property
    def bare_energy(self): 
        """The field-free energy of the level. Hyperfine shift is included in the external energy shift."""
        return self.fine_energy

    @property
    def energy(self):
        # Total energy: bare energy + external shifts (e.g. Zeeman, light shifts)
        return self.bare_energy + self.external_energy_shift

@dataclass(frozen=True, eq=False)
class J1L2FineLevel(AtomicInternalEnergyLevel): 
    """A fine-structure energy level of an atom."""
    j1: float
    l2: float
    k: float
    s2: float
    mj: float
    external_energy_shift : float = 0. # Energy shift from external fields, such as time-independent Zeeman or Stark shifts.
    lifetime: float | None=None 
    branching_ratios: dict[str, float] | None=None 
    reduced_dipole_matrix_elements: dict[str, float] | None = None
    reduced_quadrupole_matrix_elements: dict[str, float] | None = None
    hyperfine_B: float | None=None

    def __post_init__(self):
        super().__post_init__()

    @property
    def i(self):
        return 0

    @property
    def coupling_scheme(self):
        """The coupling scheme for the electronic orbital and spin angular momenta."""
        return 'j1l2'

    @property
    def name(self):
        """A unique name for the fine-structure level."""
        return ','.join([self.term_symbol, str(Fraction(self.mj))])
    
@dataclass(frozen=True, eq=False)
class J1L2HyperfineLevel(AtomicInternalEnergyLevel): 
    """A hyperfine-structure energy level of an atom: k = j1 + l2 ; J = k + s2 
        Corresponding term symbol: (2S_2 + 1)[K] """ 
    j1: float
    l2: float
    k: float
    s2: float
    i: float
    f: float
    mf: float
    gj: float
    external_energy_shift : float = 0. # Energy shift from external fields, such as time-independent Zeeman or Stark shifts.
    lifetime: float | None=None 
    branching_ratios: dict[str, float] | None = None 
    reduced_dipole_matrix_elements: dict[str, float] | None = None
    reduced_quadrupole_matrix_elements: dict[str, float] | None = None
    hyperfine_B: float | None=None

    def __post_init__(self):
        super().__post_init__()

    @property
    def coupling_scheme(self):
        """The coupling scheme for the electronic orbital and spin angular momenta."""
        return 'j1l2'

    @property
    def name(self):
        """A unique name for the hyperfine-structure level."""
        return ','.join([self.term_symbol, str(Fraction(self.f)), str(Fraction(self.mf))])

@dataclass(frozen=True, eq=False)
class J1L2BackGoudsmitLevel(AtomicInternalEnergyLevel): 
    """A hyperfine-structure energy level of an atom: k = j1 + l2 ; J = k + s2 
        Corresponding term symbol: (2S_2 + 1)[K] """ 
    j1: float
    l2: float
    k: float
    s2: float
    i: float
    mi: float
    mj: float
    gj: float
    external_energy_shift : float = 0. # Energy shift from external fields, such as time-independent Zeeman or Stark shifts.
    lifetime: float | None=None 
    branching_ratios: dict[str, float] | None = None 
    reduced_dipole_matrix_elements: dict[str, float] | None = None
    reduced_quadrupole_matrix_elements: dict[str, float] | None = None
    hyperfine_B: float | None=None

    def __post_init__(self):
        super().__post_init__()

    @property
    def coupling_scheme(self):
        """The coupling scheme for the electronic orbital and spin angular momenta."""
        return 'j1l2'

    @property
    def name(self):
        """A unique name for the hyperfine-structure level."""
        return ','.join([self.term_symbol, str(Fraction(self.mj)), str(Fraction(self.mi))])

    @property
    def hyperfine_energy_shift(self):
        """The energy shift of the level from the hyperfine interaction."""
        return self.mj * self.mi * self.hyperfine_A 

    @property
    def bare_energy(self): 
        """The field-free energy of the level. Hyperfine shift is included in the external energy shift."""
        return self.fine_energy

    @property
    def energy(self):
        # Total energy: bare energy + external shifts (e.g. Zeeman, light shifts)
        return self.bare_energy + self.external_energy_shift

# def _check_uniqueness_of_term_symbols(term_symbols: list[str], levels_data: list[dict]):
#     """Check whether the term symbol corresponds to a single energy level in the configuration data."""
#     return all([_check_uniqueness_of_term_symbol(term_symbol, levels_data) for term_symbol in term_symbols])

def _as_rational(x: float) -> sympy.Rational:
    """ Exact sympy Rational for an integer or half-integer angular momentum quantum number."""
    frac = Fraction(float(x)).limit_denominator(2)
    return sympy.Rational(frac.numerator, frac.denominator)


def _uncoupled_components(level: AtomicInternalEnergyLevel) -> list[tuple[sympy.Rational, sympy.Rational, sympy.Expr]]:
    """ Expand a level in the uncoupled basis |J, mJ> (x) |I, mI>.

        Returns a list of (mj, mi, coefficient) with coefficient = <J mJ; I mI | level>: the level's
        eigenstate_components if it has them, otherwise the pure state given by its quantum numbers, 
        using Condon-Shortley Clebsch-Gordan coefficients with J coupled before I (F = J + I).
    """
    if level.eigenstate_components is not None:
        return [(_as_rational(mj), _as_rational(mi), sympy.Float(amplitude)) for mj, mi, amplitude in level.eigenstate_components]

    if isinstance(level, (LSFineLevel, J1L2FineLevel)):
        return [(_as_rational(level.mj), sympy.Integer(0), sympy.Integer(1))]

    if isinstance(level, (LSBackGoudsmitLevel, J1L2BackGoudsmitLevel)):
        return [(_as_rational(level.mj), _as_rational(level.mi), sympy.Integer(1))]

    if isinstance(level, (LSHyperfineLevel, J1L2HyperfineLevel)):
        j, i, f, mf = (_as_rational(x) for x in (level.j, level.i, level.f, level.mf))
        components = []
        mi = -i
        while mi <= i:
            mj = mf - mi
            if abs(mj) <= j:
                coefficient = clebsch_gordan(j, i, f, mj, mi, mf)
                if coefficient != 0:
                    components.append((mj, mi, coefficient))
            mi += 1
        return components

    raise IonSimError(f"Multipole amplitudes are not supported for {type(level).__name__} levels.")


def _fine_structure_multipole_amplitude(j: sympy.Rational, mj: sympy.Rational, jp: sympy.Rational,
                                        mjp: sympy.Rational, k: int, q: int) -> sympy.Expr:
    """<J mJ| T^(k)_q |J' mJ'> / <J||T^(k)||J'> in Steck's form (Eq. 34, generalized to rank k), with the lower level J on
    the left, so this q is Steck's q = mJ - mJ'. compute_multipole_amplitude converts it to IonSim's q = m_e - m_g."""
    return (-1)**(jp - k + mj) * sympy.sqrt(2*j + 1) * wigner_3j(jp, k, j, mjp, sympy.Integer(q), -mj)


def _orbital_reduction_factor(ground_level: AtomicInternalEnergyLevel, excited_level: AtomicInternalEnergyLevel,
                              k: int) -> sympy.Expr:
    """<J||T^(k)||J'> / <L||T^(k)||L'> for LS-coupled levels; T^(k) acts on L only and S is a spectator.

    Uses Steck Eq. 36 with (F, I) -> (J, S): (-1)^(J'+L+k+S) sqrt((2J'+1)(2L+1)) {L L' k; J' J S}.
    """
    if not (hasattr(ground_level, 'l') and hasattr(excited_level, 'l')):
        raise IonSimError(f"Amplitudes in units of the orbital reduced matrix element <L||T||L'> need LS-coupled levels, "
                          f"got {type(ground_level).__name__} and {type(excited_level).__name__}.")
    l, lp = _as_rational(ground_level.l), _as_rational(excited_level.l)
    # The ground level's spin is used for both levels. For a spin-changing (intercombination) transition, e.g.
    # 1S0 -> 3P1 in 171Yb, pure LS coupling gives zero; this factor then only provides the angular dependence, and the
    # reduced matrix element must be an effective value for that transition.
    s = _as_rational(ground_level.s)
    j, jp = _as_rational(ground_level.j), _as_rational(excited_level.j)
    return (-1)**(jp + l + k + s) * sympy.sqrt((2*jp + 1) * (2*l + 1)) * wigner_6j(l, lp, k, jp, j, s)


def electric_multipole_order(ground_level: AtomicInternalEnergyLevel, excited_level: AtomicInternalEnergyLevel) -> int | None:
    """Electric multipole order of a transition from parity: 1 (E1) if the parity changes, 2 (E2) if not, None if either
    level's parity is unknown (callers decide how to treat that case)."""
    ground_parity, excited_parity = ground_level.parity, excited_level.parity
    if ground_parity is None or excited_parity is None:
        return None
    return 1 if ground_parity != excited_parity else 2


def _orbital_reduction_sign(ground_level: AtomicInternalEnergyLevel, excited_level: AtomicInternalEnergyLevel, k: int) -> float:
    """Sign of the LS orbital reduction factor <J||T^(k)||J'>/<L||T^(k)||L'>; +1 for non-LS levels or a vanishing factor."""
    if ground_level.parity is None or excited_level.parity is None:
        return 1.
    factor = float(_orbital_reduction_factor(ground_level, excited_level, k))
    return float(np.sign(factor)) if factor != 0. else 1.


def reduced_matrix_element_sign(ground_level: AtomicInternalEnergyLevel, excited_level: AtomicInternalEnergyLevel, k: int) -> float:
    """Sign of <J_ground||T^(k)||J_excited>: that of the tabulated or derived reduced element (reduced_multipole_matrix_element);
    if none is available, that of the LS orbital reduction factor; +1 if neither is available. Errors in the tabulated
    data (e.g. an element stored on the lower manifold) propagate."""
    element = reduced_multipole_matrix_element(ground_level, excited_level, k)
    if element is not None and element != 0.:
        return float(np.sign(element))
    return _orbital_reduction_sign(ground_level, excited_level, k)


def compute_multipole_amplitude(ground_level: AtomicInternalEnergyLevel, excited_level: AtomicInternalEnergyLevel,
                                multipole_order: int, q: int, include_J_J_prime_matrix_element: bool = False) -> float:
    """ Absorption amplitude <excited| T^(k)_q |ground> of an electric multipole of rank k = multipole_order, up to a
        reduced matrix element. multipole_order = 1 (2) is an E1 dipole (E2 quadrupole) transition.

        q convention (used throughout IonSim): q = m_excited - m_ground, the change of m on absorption, which matches the
        spherical components of the polarization (Polarization.dipole_components / quadrupole_components): sigma+ light
        (q = +1) raises m. The amplitude is nonzero only when m_excited = m_ground + q, and the absorption matrix element of
        a field with components eps_q is sum_q eps_q * (this amplitude).

        Relation to Steck (https://steck.us/alkalidata/rubidium87numbers.pdf), whose matrix elements have the lower level
        on the left, <F mF| e r_q |F' mF'> with q_Steck = mF - mF' = -q: since T_q^dagger = (-1)^q T_{-q} and the angular
        factors are real:
            <excited| T^(k)_q |ground> (IonSim) <==> (-1)^q <ground| T^(k)_{-q} |excited> (Steck).

        Magnitudes (line strengths, sum rules, branching) are the same; to compare a signed value with Steck's tables,
        use q_Steck = -q and multiply by (-1)^q (pi transitions, q = 0, are unchanged; sigma transitions flip sign for k = 1).

        Each level is expanded in the uncoupled basis |J mJ> (x) |I mI>; T^(k) acts only on the electronic part (mI is
        conserved), and each electronic matrix element is taken from Steck Eq. 34 with 1 -> k:
            <J mJ| T^(k)_q' |J' mJ'> = <J||T^(k)||J'> (-1)^(J'-k+mJ) sqrt(2J+1) (J' k J; mJ' q' -mJ)
        (J the lower level, q' = q_Steck). For two |F, mF> levels this reproduces Steck Eqs. 35-36 with 1 -> k:
            <F mF| T^(k)_q' |F' mF'> = <J||T^(k)||J'> (-1)^(F'-k+mF) sqrt(2F+1) (F' k F; mF' q' -mF)
                                       x (-1)^(F'+J+k+I) sqrt((2F'+1)(2J+1)) {J J' k; F' F I}
        and it also covers |mJ, mI> (Back-Goudsmit) levels and any mixture of the two bases. The reduced matrix elements
        keep Steck's convention <J||T^(k)||J'> with the lower level J first (see reduced_dipole_matrix_element).

        Units:
            include_J_J_prime_matrix_element=False (default): units of <J||T^(k)||J'>. Summed over every sublevel of the
                excited manifold and over q, the total strength out of any ground sublevel is 1.
            include_J_J_prime_matrix_element=True: units of the orbital reduced matrix element <L||T^(k)||L'>, i.e. the
                result is multiplied by <J||T^(k)||J'>/<L||T^(k)||L'> (LS-coupled levels only).

        Levels with eigenstate_components (e.g. at nonzero magnetic field) are superpositions of uncoupled |mJ, mI> states, 
            Other levels are taken as pure states of their labeled basis. The mixing of different J by the field is not included.
    """
    k = multipole_order
    if k not in (1, 2):
        raise IonSimError(f"Multipole order must be 1 (E1 dipole) or 2 (E2 quadrupole), got {multipole_order}.")
    possible_q = list(range(-k, k + 1))
    if q not in possible_q:
        raise IonSimError(f"q={q} is not possible for multipole order k={k}; possible q values are {possible_q}.")
    if ground_level.i != excited_level.i:
        raise IonSimError(f"Nuclear spin must be the same in both levels, got {ground_level.i} and {excited_level.i}.")

    j, jp = _as_rational(ground_level.j), _as_rational(excited_level.j)
    amplitude = sympy.Integer(0)
    for mj, mi, c_ground in _uncoupled_components(ground_level):
        for mjp, mip, c_excited in _uncoupled_components(excited_level):
            # T^(k) does not act on the nucleus, and absorption with this q needs mJ' = mJ + q.
            if mi != mip or mjp != mj + q:
                continue
            # <e| T_q |g> = (-1)^q <g| T_{-q} |e> (real angular factors), with <g| T_{-q} |e> in Steck's form.
            amplitude += c_ground * c_excited * (-1)**q * _fine_structure_multipole_amplitude(j, mj, jp, mjp, k, -q)
    if include_J_J_prime_matrix_element and amplitude != 0:
        amplitude *= _orbital_reduction_factor(ground_level, excited_level, k)
    return float(sympy.simplify(amplitude))


def compute_dipole_amplitude(ground_level: AtomicInternalEnergyLevel, excited_level: AtomicInternalEnergyLevel, q: int) -> float:
    """E1 absorption amplitude <excited| r_q |ground>, q = m_excited - m_ground, in units of the reduced matrix element
        <J||e r||J'>. See compute_multipole_amplitude (multipole_order = 1), including the relation to Steck's q.
    """
    return compute_multipole_amplitude(ground_level, excited_level, 1, q)


def compute_hyperfine_clebsch_gordan_coefficient(ground_level: AtomicInternalEnergyLevel, excited_level: AtomicInternalEnergyLevel,
                                                 q: int, multipole_order: int) -> float:
    """Angular (Clebsch-Gordan) part of <excited| T^(k)_q |ground>, q = m_excited - m_ground, in units of <J||T^(k)||J'>.

        See compute_multipole_amplitude.
    """
    return compute_multipole_amplitude(ground_level, excited_level, multipole_order, q, include_J_J_prime_matrix_element=False)


def reduced_multipole_matrix_element(ground_level: AtomicInternalEnergyLevel, excited_level: AtomicInternalEnergyLevel, multipole_order: int) -> float | None:
    """ Reduced matrix element <J_ground || T^(k) || J_excited> / (e a0^k) of the electric multipole of rank
        k = multipole_order, in Steck's convention, or None if not available:
            k = 1 (E1): T^(1) = e r,             in units of e a0    (config key reduced_dipole_matrix_elements)
            k = 2 (E2): T^(2) = e r^2 C^(2),     in units of e a0^2  (config key reduced_quadrupole_matrix_elements)
        with C^(k)_q = sqrt(4 pi / (2k + 1)) Y_kq (C^(2)_0 = (3 cos^2 theta - 1)/2); e r^2 C^(2) is the quadrupole operator
        of the standard E2 decay rate below.

        Steck convention (lower level J first, as in compute_multipole_amplitude):
            <J mJ| T^(k)_q |J' mJ'> = <J||T^(k)||J'> (-1)^(J'-k+mJ) sqrt(2J+1) (J' k J; mJ' q -mJ),
        so that the strength out of a lower sublevel summed over upper sublevels is |<J||T^(k)||J'>|^2 and the partial
        decay rate of the upper manifold into the lower one is
            Gamma * branching_ratio = omega_0^(2k+1) / (N_k eps0 hbar c^(2k+1)) (2J + 1)/(2J' + 1) |<J||T^(k)||J'>|^2,
        N_1 = 3 pi, N_2 = 60 pi.

        Note: tables in the Edmonds convention (line strength S = |<J||T^(k)||J'>|^2, used e.g. for most E2 data) are
        larger by sqrt(2J + 1), J the lower level; divide by it before entering them in a config file.

        A tabulated value (the config key above, on the excited level, keyed by the ground term symbol) is used when present. 
        Otherwise the element is derived from the excited level's lifetime and branching ratio by inverting the
        relation above (in derived_reduced_multipole_matrix_element()), or None if that is not possible.
    """
    _MULTIPOLE_NAMES = {1: 'dipole', 2: 'quadrupole'}
    _REDUCED_ELEMENT_ATTRIBUTES = {1: 'reduced_dipole_matrix_elements', 2: 'reduced_quadrupole_matrix_elements'}
    if multipole_order not in _REDUCED_ELEMENT_ATTRIBUTES:
        raise IonSimError(f"Multipole order must be 1 (E1 dipole) or 2 (E2 quadrupole), got {multipole_order}.")
    attribute = _REDUCED_ELEMENT_ATTRIBUTES[multipole_order]
    elements = getattr(excited_level, attribute, None)
    if elements and ground_level.term_symbol in elements:
        return float(elements[ground_level.term_symbol])
    reverse = getattr(ground_level, attribute, None)
    if reverse and excited_level.term_symbol in reverse:
        raise IonSimError(f"A reduced {_MULTIPOLE_NAMES[multipole_order]} matrix element for {ground_level.term_symbol} -> "
                          f"{excited_level.term_symbol} is stored on the lower manifold {ground_level.term_symbol}. As for "
                          f"branching_ratios, store it on the upper manifold ({excited_level.term_symbol}), keyed by the lower "
                          f"manifold's term symbol.")
    return derived_reduced_multipole_matrix_element(ground_level, excited_level, multipole_order)


def reduced_dipole_matrix_element(ground_level: AtomicInternalEnergyLevel, excited_level: AtomicInternalEnergyLevel) -> float | None:
    """ E1 reduced matrix element <J_ground || e r || J_excited> / (e a0) (Steck convention), or None if not available.
        See reduced_multipole_matrix_element. """
    return reduced_multipole_matrix_element(ground_level, excited_level, 1)


def reduced_quadrupole_matrix_element(ground_level: AtomicInternalEnergyLevel, excited_level: AtomicInternalEnergyLevel) -> float | None:
    """ E2 reduced matrix element <J_ground || e r^2 C^(2) || J_excited> / (e a0^2) (Steck convention), or None if not
        available. See reduced_multipole_matrix_element. """
    return reduced_multipole_matrix_element(ground_level, excited_level, 2)


def derived_reduced_multipole_matrix_element(ground_level: AtomicInternalEnergyLevel, excited_level: AtomicInternalEnergyLevel, multipole_order: int) -> float | None:
    """ Reduced element <J_ground || T^(k) || J_excited> / (e a0^k) (Steck convention, see reduced_multipole_matrix_element)
        derived from the excited level's lifetime and branching ratio into the ground manifold, or None if they are not
        available:

            |<J||T^(k)||J'>| = sqrt( (branching_ratio / lifetime) N_k eps0 hbar c^(2k+1) (2J' + 1) / (omega_0^(2k+1) (2J + 1)) ) / (e a0^k)

        with omega_0 the difference of the manifolds' fine-structure energies. Conventions follow the config data:
            - branching_ratios is keyed by the ground term symbol; a level without branching_ratios is taken to decay only
              to this ground manifold (as in DissipatorSpontaneousEmission). A ground manifold missing from
              branching_ratios is not a decay channel, and None is returned.
            - The decay must have multipole order k: E1 if the parity changes, E2 if it does not. Levels without a known
              parity (e.g. j1l2 coupling) are assumed E1, as in DissipatorSpontaneousEmission. None is returned otherwise.
            - The whole partial rate is attributed to the Ek decay. Within one term (same n, L and S, e.g. D3/2 and D5/2),
              where M1 emission dominates, no E2 element is derived (None). Other parity-conserving decays with a
              competing M1 rate give an overestimated E2 element.
            - The excited manifold must lie above the ground manifold (None otherwise).
            - Sign: the sign of the LS orbital reduction factor <J||T^(k)||J'>/<L||T^(k)||L'> (Steck Eq. 36), so that elements
              derived for different fine-structure manifolds keep the same relative signs as the orbital-units (6j)
              amplitudes. The sign is +1 when that factor is unavailable (non-LS levels) or vanishes (e.g. spin-forbidden
              lines in pure LS).
            - see reference https://arxiv.org/pdf/quant-ph/9702053 for k = 2 in eq. 5.10, https://steck.us/alkalidata/rubidium87numbers.1.6.pdf for k = 1 (eq. 38) 
    """
    # Tabulated reduced elements per multipole order (config key of the excited level) and the decay-rate denominators N_k
    # in Gamma * branching_ratio = omega_0^(2k+1) / (N_k eps0 hbar c^(2k+1)) (2J + 1)/(2J' + 1) |<J||T^(k)||J'>|^2.
    _DECAY_RATE_DENOMINATORS = {1: 3. * np.pi, 2: 60. * np.pi}

    k = multipole_order
    if k not in _DECAY_RATE_DENOMINATORS:
        raise IonSimError(f"Multipole order must be 1 (E1 dipole) or 2 (E2 quadrupole), got {multipole_order}.")
    lifetime = getattr(excited_level, 'lifetime', None)
    if not isinstance(lifetime, (int, float)) or lifetime <= 0:
        return None
    branching_ratios = getattr(excited_level, 'branching_ratios', None)
    if branching_ratios is None:
        branching_ratio = 1.
    elif ground_level.term_symbol in branching_ratios:
        branching_ratio = float(branching_ratios[ground_level.term_symbol])
    else:
        return None
    if branching_ratio <= 0.:
        return None

    decay_order = electric_multipole_order(ground_level, excited_level)
    if (1 if decay_order is None else decay_order) != k:
        return None  # the decay is not of this multipole order (unknown parity is assumed E1)
    if k == 2 and all(getattr(ground_level, attribute, None) is not None
                      and getattr(ground_level, attribute, None) == getattr(excited_level, attribute, None)
                      for attribute in ('n', 'l', 's')):
        return None  # fine-structure levels of one term (e.g. D3/2 and D5/2) decay mainly by M1, not E2

    omega_0 = excited_level.fine_energy - ground_level.fine_energy
    if omega_0 <= 0.:
        return None  # not a decay of the 'excited' level into the 'ground' level
    j, jp = float(ground_level.j), float(excited_level.j)
    magnitude_SI = np.sqrt(branching_ratio / lifetime * _DECAY_RATE_DENOMINATORS[k] * const.epsilon_0 * const.hbar
                           * const.c**(2*k + 1) * (2. * jp + 1.) / (omega_0**(2*k + 1) * (2. * j + 1.)))
    magnitude = magnitude_SI / (const.e * const.value('Bohr radius')**k)

    return float(_orbital_reduction_sign(ground_level, excited_level, k) * magnitude)


def derived_reduced_dipole_matrix_element(ground_level: AtomicInternalEnergyLevel, excited_level: AtomicInternalEnergyLevel) -> float | None:
    """ E1 element derived from lifetime and branching ratio; see derived_reduced_multipole_matrix_element. """
    return derived_reduced_multipole_matrix_element(ground_level, excited_level, 1)


def compute_rabi_frequency_between_atomic_levels(ground_level: AtomicInternalEnergyLevel, excited_level: AtomicInternalEnergyLevel,
                                                 polarization_components: dict[int, complex], atomic_levels: list[AtomicInternalEnergyLevel],
                                                 multipole_order: int, peak_E0_amplitude: float, wavenumber: float | None = None) -> complex | float:
    """ Computes the Rabi frequency between a ground level |g> and an excited level |e>, given polarization components and selection rules. 

        See compute_coupling_amplitude_between_atomic_levels; wavenumber (rad/m) is required for multipole_order = 2.
    """  
    return peak_E0_amplitude * compute_coupling_amplitude_between_atomic_levels(ground_level, excited_level, polarization_components,
                                                                                atomic_levels, multipole_order, wavenumber)


def compute_coupling_amplitude_between_atomic_levels(ground_level: AtomicInternalEnergyLevel, excited_level: AtomicInternalEnergyLevel,
                                                     polarization_components: dict[int, complex], atomic_levels: list[AtomicInternalEnergyLevel],
                                                     multipole_order: int, wavenumber: float | None = None) -> complex | float:
    """ Computes a coupling amplitude (up to a electric field amplitude) between a ground level |g> and an excited level |e>, given polarization components and selection rules. 

        Returns Omega/E0, the Rabi frequency per unit electric field amplitude, where E0 is the real field amplitude
        (E = E0 Re[eps e^{i(k.r - omega t)}], intensity c eps0 E0^2 / 2) and the absorption element of the coupling is
        (Omega/2)|e><g|.

        E1: Omega = <e| e r . eps |g> E0 / hbar (Steck's convention, e.g. I/I_sat = 2 Omega^2 / Gamma^2). 
            - Uses the reduced dipole matrix element (tabulated, or derived from the lifetime; reduced_multipole_matrix_element)
              if available, for a Rabi frequency in physical units.
            - Otherwise the Rabi frequency is in units of the orbital reduced matrix element <L||r||L'> / a0,
                i.e. it assumes <L||r||L'> = 1 a0.

        E2: Omega = e E0 k <e| (eps.r)(n.r) |g> / (2 hbar) (times i, see below).
            - Uses the reduced quadrupole matrix element <J||e r^2 C^(2)||J'> (tabulated, or derived from the lifetime)
              if available, for a Rabi frequency in physical units.
            - Otherwise it is in units of the orbital reduced element <L||r^2 C^(2)||L'> / a0^2 (Steck convention, lower
              level first; for S <-> D this equals the radial integral <r^2>/a0^2), i.e. it assumes 1 a0^2.
            This follows from the multipolar (PZW) Hamiltonian H_E2 = -(e/2) sum_ij x_i x_j d_i E_j
            = -(1/6) sum_ij Q_ij d_i E_j, with Q_ij = e(3 x_i x_j - r^2 delta_ij); the same Hamiltonian reproduces the
            standard spontaneous E2 rate A = omega^5 |<J||Q||J'>|^2 / (60 pi eps0 hbar c^5 (2J'+1)) (Q = e r^2 C^(2), Edmonds).
            - see https://arxiv.org/pdf/quant-ph/9702053 eq. 4.2, 4.8 

        polarization_components maps q to the polarization's rank-k spherical component: eps_q for E1
        (Polarization.dipole_components), C_q for E2 (Polarization.quadrupole_components), with q = m_e - m_g.
            The absorption matrix element is <e| T^(k) . eps |g> = sum_q c_q <e| T^(k)_q |g>, with <e| T^(k)_q |g> from
            compute_multipole_amplitude (same q convention).

        E2 uses the field gradient of a plane wave, E0 eps exp(i k n.r): the coupling is (i k E0 / 2) sum_ij eps_i n_j x_i x_j,
        and sum_ij eps_i n_j x_i x_j = sqrt(2/3) r^2 sum_q C_q C^(2)_q, so E2 carries an extra factor (i k a0 / 2) sqrt(2/3)
        relative to E1. The factor i (from the gradient) is the phase of the E2 element relative to the E1 convention
        above. wavenumber (rad/m) is required for E2. The sqrt(2/3) comes from IonSim's normalization for the rank-2 basis.
    """  
    if ground_level not in atomic_levels:
        raise ValueError(f"Ground level {ground_level.name} not found in the atomic structure {atomic_levels}.")
    if excited_level not in atomic_levels:
        raise ValueError(f"Excited level {excited_level.name} not found in the atomic structure {atomic_levels}.")
    if multipole_order != 1 and multipole_order != 2:
        raise ValueError(f"Multipole order be either 1 or 2, corresponding to E1 dipole or E2 quadrupole transitions. Received {multipole_order}.")
    q_values = range(-multipole_order, multipole_order + 1)
    if not isinstance(polarization_components, dict) or set(polarization_components) != set(q_values):
        raise IonSimError(f"polarization_components must be a dict keyed by q = {list(q_values)} for multipole order "
                          f"{multipole_order}, e.g. Polarization.dipole_components(quantization_axis) or "
                          f"Polarization.quadrupole_components(propagation_direction, quantization_axis).")

    # With a tabulated or lifetime-derived <J||T^(k)||J'>: angular amplitudes in units of <J||T^(k)||J'> (Steck), times its
    # value in e a0^k. Otherwise: angular amplitudes in units of the orbital reduced element <L||T^(k)||L'>, taken as 1 a0^k.
    reduced_element = reduced_multipole_matrix_element(ground_level, excited_level, multipole_order)
    in_orbital_units = reduced_element is None

    # Absorption matrix element <e| T . eps |g> = sum_q c_q <e| T_q |g>.
    matrix_element = sum(polarization_components[q]
                         * compute_multipole_amplitude(ground_level, excited_level, multipole_order, q,
                                                       include_J_J_prime_matrix_element=in_orbital_units)
                         for q in q_values)
    if reduced_element is not None:
        matrix_element *= reduced_element

    # The absorption part of -d.E is -(E0/2) <e|d.eps|g> e^{-i omega t}; with (hbar Omega/2) for that element,
    # Omega = E0 |<e|d.eps|g>| / hbar. Checked against Steck's 87Rb D2 cycling-transition saturation intensity.
    scientific_consts = const.e * const.value('Bohr radius') / const.hbar
    coupling = matrix_element * scientific_consts
    if multipole_order == 2:
        if wavenumber is None:
            raise IonSimError("E2 coupling amplitudes need the laser wavenumber (rad/m).")
        # The 1/2 is the 1/2 of H_E2 = -(e/2) x_i x_j d_i E_j (see the docstring); benchmarked against a direct
        # spherical-harmonic calculation and, through the golden rule, the standard E2 decay rate.
        coupling *= 0.5 * 1j * wavenumber * const.value('Bohr radius') * np.sqrt(2. / 3.)
    return coupling
