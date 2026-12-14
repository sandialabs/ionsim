#***************************************************************************************************
# Copyright 2026 National Technology & Engineering Solutions of Sandia, LLC (NTESS).
# Under the terms of Contract DE-NA0003525 with NTESS, the U.S. Government retains certain rights
# in this software.
# Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except
# in compliance with the License. You may obtain a copy of the License at
# http://www.apache.org/licenses/LICENSE-2.0 or in the LICENSE.md file in the root IonSim directory.
#***************************************************************************************************

""" Optional, opt-in providers that supply atomic-manifold data which is not tabulated in the shipped species YAML
    config files (ionsim/atomic_config_data/<species>.yaml).

    ionsim normally reads *tabulated literals* for each manifold (energies, hyperfine A/B, lifetimes, branching ratios)
    from those YAML files. For Rydberg work it is common to need a manifold that is not in the file (e.g. 53 P3/2 of
    87Rb). Rather than edit the shipped file, an AtomicDataProvider can compute the missing manifold on demand and
    hand it to AtomicStructure.from_species in exactly the YAML schema the parser expects (see config.MANIFOLD_*).

    Design:
      - Opt-in, never implicit. AtomicStructure.from_species only consults a provider when the caller passes one
        (data_provider=...) or use_arc=True. With no provider the behaviour is byte-for-byte identical to before, so
        results stay reproducible from the YAML alone.
      - ARC is an optional dependency. Nothing here is imported at package import time; the ARC import is lazy and
        guarded, raising a clear IonSimError if ARC is requested but not installed.
      - Non-destructive and idempotent. A provider only supplies manifolds that are *missing*; it never overrides or
        duplicates a shipped manifold (that check lives in from_species).

    The ArcDataProvider ports the logic proven in the standalone Rydberg-gate script (ARC getEnergy / getStateLifetime
    / getHFSCoefficients / getTransitionRate), generalised across ARC-supported alkali species.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from fractions import Fraction
import warnings

from ionsim.ionsim_error import IonSimError
from ionsim.config import MANIFOLD_REQUIRED_KEYS, MANIFOLD_SCHEMA_KEYS

# Physical constants (SI) for the ARC eV -> Hz conversion. getEnergy returns eV relative to the ionisation limit, so a
# level-minus-ground energy difference (eV) times e/h is a transition frequency (Hz).
_H_PLANCK = 6.62607015e-34    # J s
_E_CHARGE = 1.602176634e-19   # C

# Fallback hyperfine A (Hz) used when ARC has no measured HFS data for a requested level. The config parser requires a
# numeric hyperfine_A; the exact value is irrelevant whenever only a single mJ sublevel of the manifold is populated.
_DEFAULT_HYPERFINE_A_HZ = 1.0e3

# ionsim species name -> (ARC class name, ground-state (n, l, j)). The ground state fixes the fine_energy = 0 reference,
# matching the YAML convention. Extend this map to support more ARC alkalis.
_ARC_SPECIES = {
    '87Rb': ('Rubidium87', (5, 0, 0.5)),
    '85Rb': ('Rubidium85', (5, 0, 0.5)),
    '133Cs': ('Caesium', (6, 0, 0.5)),
    '7Li': ('Lithium7', (2, 0, 0.5)),
    '6Li': ('Lithium6', (2, 0, 0.5)),
    '23Na': ('Sodium', (3, 0, 0.5)),
    '39K': ('Potassium39', (4, 0, 0.5)),
    '40K': ('Potassium40', (4, 0, 0.5)),
    '41K': ('Potassium41', (4, 0, 0.5)),
}

_ORBITAL_L = {'S': 0, 'P': 1, 'D': 2, 'F': 3}


def _parse_term_symbol(term_symbol: str) -> tuple[int, int, float]:
    """ Parse an LS term symbol such as '53 S1/2' or '6P3/2' into (n, l, j).

        Accepts an optional space between n and the orbital letter. Raises IonSimError on anything it cannot parse into
        a single n, a single orbital letter, and a trailing j (integer or half-integer).
    """
    text = term_symbol.replace(' ', '')
    letters = [c for c in _ORBITAL_L if c in text]
    if len(letters) != 1:
        raise IonSimError(f"Cannot parse a single orbital letter {list(_ORBITAL_L)} from term symbol {term_symbol!r}; found {letters}.")
    letter = letters[0]
    l = _ORBITAL_L[letter]
    n_text, j_text = text.split(letter, 1)
    if not n_text.isdigit():
        raise IonSimError(f"Cannot parse the principal quantum number n from term symbol {term_symbol!r} (got {n_text!r}).")
    n = int(n_text)
    try:
        j = float(Fraction(j_text))
    except (ValueError, ZeroDivisionError):
        raise IonSimError(f"Cannot parse the total angular momentum j from term symbol {term_symbol!r} (got {j_text!r}).")
    return n, l, j


class AtomicDataProvider(ABC):
    """ Base class for an opt-in source of manifold data that is not in a species' shipped YAML config.

        Implementations return a manifold dict in the YAML schema (config.MANIFOLD_SCHEMA_KEYS) for a given species and
        term symbol, or None if they cannot supply it. AtomicStructure.from_species consults a provider only for
        manifolds that are missing from the config file.
    """

    @abstractmethod
    def get_manifold(self, species: str, term_symbol: str) -> dict | None:
        """ Return a YAML-schema manifold dict for (species, term_symbol), or None if this provider cannot supply it.

            The returned dict must contain at least config.MANIFOLD_REQUIRED_KEYS and use the same units as the YAML
            files (energies in Hz referenced to the ground manifold, lifetimes in seconds).
        """
        raise NotImplementedError


def _validate_manifold_dict(entry: dict, term_symbol: str) -> dict:
    """ Check a provider-produced manifold dict against the YAML schema: required keys present, no unknown keys, and the
        term symbol matches the request. Returns the dict unchanged.
    """
    missing = MANIFOLD_REQUIRED_KEYS - set(entry)
    if missing:
        raise IonSimError(f"Manifold data for '{term_symbol}' is missing required keys {sorted(missing)}. "
                          f"Required: {sorted(MANIFOLD_REQUIRED_KEYS)}.")
    unknown = set(entry) - MANIFOLD_SCHEMA_KEYS
    if unknown:
        raise IonSimError(f"Manifold data for '{term_symbol}' has unknown keys {sorted(unknown)}. "
                          f"Allowed: {sorted(MANIFOLD_SCHEMA_KEYS)}.")
    if entry.get('term_symbol') != term_symbol:
        raise IonSimError(f"Manifold data term_symbol {entry.get('term_symbol')!r} does not match the requested {term_symbol!r}.")
    return entry


class ArcDataProvider(AtomicDataProvider):
    """ Computes missing alkali manifolds with ARC (Alkali Rydberg Calculator), an optional dependency.

        Example:
            from ionsim import AtomicStructure, ArcDataProvider
            atoms = AtomicStructure.from_species(
                '87Rb', term_symbols=['S1/2', '53 S1/2', '53 P3/2'],
                quantum_numbers=[...], data_provider=ArcDataProvider(temperature=300.))

        Args:
            temperature: Temperature (K) for ARC's finite-temperature (BBR-summed) lifetime and transition rates. A
                positive value makes lifetimes temperature dependent, so document it when sharing results.
            include_levels_up_to: Max principal quantum number ARC sums over for finite-temperature lifetimes; must be
                > n of the requested level (ARC requirement). Clamped up to n + 1 internally if too small.
            decay_branches: Optional {species: [(ground_term_symbol, (n, l, j)), ...]} listing the lower manifolds to
                compute branching ratios into (fraction of the level's total decay). Needed by
                DissipatorSpontaneousEmission to route modeled decay vs. the sink. If omitted, no branching_ratios are
                added (the level is then assumed to decay entirely to one ground manifold, or all to the sink).
            hyperfine_A_overrides: Optional {term_symbol: A_in_Hz} to supply hyperfine A for levels ARC lacks HFS data
                for, instead of the generic fallback.
    """

    def __init__(self, temperature: float = 0., include_levels_up_to: int = 0,
                 decay_branches: dict[str, list[tuple[str, tuple[int, int, float]]]] | None = None,
                 hyperfine_A_overrides: dict[str, float] | None = None):
        self.temperature = float(temperature)
        self.include_levels_up_to = int(include_levels_up_to)
        self.decay_branches = decay_branches or {}
        self.hyperfine_A_overrides = hyperfine_A_overrides or {}

    @staticmethod
    def _import_arc():
        """ Lazily import ARC, raising an actionable IonSimError if it is not installed. """
        try:
            import arc  # noqa: F401
        except ImportError as error:
            raise IonSimError(
                "ArcDataProvider requires the optional dependency ARC (Alkali Rydberg Calculator), which is not "
                "installed. Install it with `pip install ARC-Alkali-Rydberg-Calculator`.") from error
        return arc

    @classmethod
    def _atom(cls, species: str):
        """ The ARC atom object for an ionsim species name, or raise if the species is not mapped/supported. """
        arc = cls._import_arc()
        if species not in _ARC_SPECIES:
            raise IonSimError(f"ArcDataProvider has no ARC class mapped for species '{species}'. "
                              f"Supported species: {sorted(_ARC_SPECIES)}.")
        arc_class_name, _ground = _ARC_SPECIES[species]
        arc_class = getattr(arc, arc_class_name, None)
        if arc_class is None:
            raise IonSimError(f"The installed ARC has no class '{arc_class_name}' for species '{species}'.")
        return arc_class()

    def get_manifold(self, species: str, term_symbol: str) -> dict | None:
        """ Build a YAML-schema manifold dict for (species, term_symbol) from ARC. Returns None only if the term symbol
            cannot be parsed as an alkali LS level this provider understands; otherwise raises on genuine errors.
        """
        if species not in _ARC_SPECIES:
            return None
        try:
            n, l, j = _parse_term_symbol(term_symbol)
        except IonSimError:
            return None
        return self._build_entry(species, term_symbol, n, l, j)

    def _build_entry(self, species: str, term_symbol: str, n: int, l: int, j: float) -> dict:
        atom = self._atom(species)
        _, (ng0, lg0, jg0) = _ARC_SPECIES[species]

        # fine_energy (Hz), referenced to the species ground manifold (= 0), matching the YAML convention.
        e_level_eV = atom.getEnergy(n, l, j)
        e_ground_eV = atom.getEnergy(ng0, lg0, jg0)
        fine_energy_hz = (e_level_eV - e_ground_eV) * _E_CHARGE / _H_PLANCK

        # lifetime (s). Finite temperature requires includeLevelsUpTo > n.
        if self.temperature and self.temperature > 0.1:
            include_up_to = max(self.include_levels_up_to, n + 1)
            lifetime_s = atom.getStateLifetime(n, l, j, temperature=self.temperature, includeLevelsUpTo=include_up_to)
        else:
            lifetime_s = atom.getStateLifetime(n, l, j)

        # hyperfine_A (Hz). ARC may lack HFS data for a Rydberg level; use an override or a warned fallback.
        if term_symbol in self.hyperfine_A_overrides:
            hyperfine_A_hz = float(self.hyperfine_A_overrides[term_symbol])
        else:
            try:
                hyperfine_A_hz, _hyperfine_B_hz = atom.getHFSCoefficients(n, l, j)
            except Exception:
                warnings.warn(f"ARC has no hyperfine data for '{term_symbol}' of {species}; using fallback "
                              f"hyperfine_A = {_DEFAULT_HYPERFINE_A_HZ} Hz. Pass hyperfine_A_overrides to set it "
                              f"explicitly.", stacklevel=2)
                hyperfine_A_hz = _DEFAULT_HYPERFINE_A_HZ

        entry = {
            'term_symbol': term_symbol,
            'coupling_scheme': 'ls',
            'fine_energy': float(fine_energy_hz),
            'hyperfine_A': float(hyperfine_A_hz),
            'lifetime': float(lifetime_s),
            'n': int(n),
            's': 0.5,
            'provenance': {'source': 'ARC', 'temperature': self.temperature, 'n': int(n), 'l': int(l), 'j': float(j)},
        }

        # Optional branching ratios into selected lower manifolds (fraction of total decay).
        branches = self.decay_branches.get(species)
        if branches:
            total_rate = 1.0 / lifetime_s
            branching = {}
            for ground_term, (ng, lg, jg) in branches:
                rate_to = atom.getTransitionRate(n, l, j, ng, lg, jg, temperature=self.temperature)
                branching[ground_term] = float(rate_to / total_rate)
            entry['branching_ratios'] = branching

        return _validate_manifold_dict(entry, term_symbol)

    def transition_rate(self, species: str, lower: tuple[int, int, float], upper: tuple[int, int, float],
                        temperature: float | None = None) -> float:
        """ ARC transition rate (1/s) between two levels given as (n, l, j), at a temperature (defaults to self.temperature).

            This is a *dynamics* parameter (e.g. a blackbody-radiation collapse rate), deliberately kept separate from
            manifold (level) data. Direction (which of lower/upper is the source) is passed through to ARC as given.
        """
        atom = self._atom(species)
        T = self.temperature if temperature is None else float(temperature)
        nl, ll, jl = lower
        nu, lu, ju = upper
        return float(atom.getTransitionRate(nl, ll, jl, nu, lu, ju, temperature=T))

    def to_yaml(self, species: str, term_symbols: list[str]) -> str:
        """ Render the requested manifolds as a YAML block ready to paste into a species config file, so a prototype
            run can be frozen (no longer depending on ARC). Energies are in Hz, lifetimes in seconds, as in the files.
        """
        import yaml
        entries = []
        for term_symbol in term_symbols:
            entry = self.get_manifold(species, term_symbol)
            if entry is None:
                raise IonSimError(f"ArcDataProvider could not produce manifold '{term_symbol}' for {species}.")
            entry = dict(entry)
            entry.pop('provenance', None)   # provenance is runtime metadata, not part of the on-disk schema
            entries.append(entry)
        return yaml.safe_dump({'levels': entries}, sort_keys=False)


def arc_transition_rate(species: str, lower: tuple[int, int, float], upper: tuple[int, int, float],
                        temperature: float = 0.) -> float:
    """ Convenience wrapper: ARC transition rate (1/s) between two (n, l, j) levels of an alkali species at a temperature.

        Thin, opt-in, lazy-importing helper for scripts that want a physical BBR/decay rate without importing ARC
        themselves. Equivalent to ArcDataProvider(temperature=temperature).transition_rate(species, lower, upper).
    """
    return ArcDataProvider(temperature=temperature).transition_rate(species, lower, upper)