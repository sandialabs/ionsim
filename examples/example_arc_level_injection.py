#***************************************************************************************************
# Copyright 2026 National Technology & Engineering Solutions of Sandia, LLC (NTESS).
# Under the terms of Contract DE-NA0003525 with NTESS, the U.S. Government retains certain rights
# in this software.
# Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except
# in compliance with the License. You may obtain a copy of the License at
# http://www.apache.org/licenses/LICENSE-2.0 or in the LICENSE.md file in the root IonSim directory.
#***************************************************************************************************

""" Minimal example: inject an atomic manifold that is NOT in the shipped species YAML, at runtime.

    ionsim reads tabulated manifold data from ionsim/atomic_config_data/<species>.yaml. For 87Rb the only Rydberg
    manifold shipped is '53 S1/2'. Here we ask for '53 P3/2' as well -- a manifold the config file does not contain --
    and let an AtomicDataProvider supply it, without editing any shipped file.

    The example runs in two modes:
      1. use_arc=True / ArcDataProvider: compute the missing manifold from ARC (requires the optional dependency
         `pip install ARC-Alkali-Rydberg-Calculator`). This is the real feature.
      2. A tiny hand-written MockRydbergProvider: subclass AtomicDataProvider and return the manifold dict directly,
         so the example (and the mechanism) can be demonstrated with no third-party dependency. This is also the
         pattern you would use to plug in any other data source.

    Run:  python examples/example_arc_level_injection.py
"""

import numpy as np

import ionsim as ism
from ionsim import AtomicStructure, AtomicDataProvider, ArcDataProvider


# Term symbol that is NOT in 87Rb.yaml (which ships S1/2, P1/2, P3/2, 6 P3/2, 53 S1/2 only).
MISSING_TERM_SYMBOL = '53 P3/2'


class MockRydbergProvider(AtomicDataProvider):
    """ A stand-in data provider that returns a canned '53 P3/2' manifold for 87Rb.

        This shows the provider contract: get_manifold returns a dict in the YAML schema (energies in Hz referenced to
        the ground manifold, lifetime in seconds), or None if it cannot supply the request. The numbers here are
        representative placeholders -- for real physics use ArcDataProvider. Any provider (a database lookup, a
        different physics package, a cache, ...) can be written the same way.
    """

    def get_manifold(self, species: str, term_symbol: str) -> dict | None:
        if species == '87Rb' and term_symbol == MISSING_TERM_SYMBOL:
            return {
                'term_symbol': MISSING_TERM_SYMBOL,
                'coupling_scheme': 'ls',
                'fine_energy': 1009.9e12,   # Hz, ref to 5S1/2 = 0 (representative placeholder)
                'hyperfine_A': 1.0e3,       # Hz (placeholder; ARC often lacks Rydberg HFS)
                'lifetime': 1.0e-4,         # s (placeholder)
                'n': 53,
                's': 0.5,
                'branching_ratios': {'S1/2': 1.0},
            }
        return None   # not something this provider knows about


def build_atom(provider: AtomicDataProvider):
    """ Build an 87Rb structure that includes the normally-missing 53 P3/2 manifold via the given provider.

        Requesting '53 P3/2' in term_symbols would normally raise IonSimError ('Term symbols [...] not found'); passing
        a data_provider lets from_species fill it in. We request one sublevel of each manifold by quantum numbers.
    """
    quantum_numbers = [
        {'n': 5,  'l': 0, 'j': 0.5, 'f': 1, 'mf': 0},                 # |0> = 5S1/2 F=1 mF=0
        {'n': 5,  'l': 0, 'j': 0.5, 'f': 2, 'mf': 0},                 # |1> = 5S1/2 F=2 mF=0
        {'n': 53, 'l': 0, 'j': 0.5, 'mj': 0.5, 'mi': -0.5},           # |r> = 53S1/2 (shipped)
        {'n': 53, 'l': 1, 'j': 1.5, 'mj': 1.5, 'mi': -0.5},           # |b> = 53P3/2 (INJECTED)
    ]
    return AtomicStructure.from_species(
        '87Rb',
        term_symbols=['S1/2', '53 S1/2', MISSING_TERM_SYMBOL],
        quantum_numbers=quantum_numbers,
        level_aliases=['0', '1', 'r', 'b'],
        magnetic_field=8.5,            # gauss; needed for the |mJ, mI> Rydberg sublevels
        data_provider=provider,
    )


def show(atom, label):
    print(f"\n--- {label} ---")
    for level in atom.energy_levels:
        print(f"  alias {level.alias!r:4}  term {level.term_symbol!r:10}  "
              f"energy/2pi = {level.energy / (2 * np.pi) / 1e12:12.6f} THz")
    injected = next(l for l in atom.energy_levels if l.term_symbol == MISSING_TERM_SYMBOL)
    print(f"  -> injected manifold {MISSING_TERM_SYMBOL!r} is present as alias {injected.alias!r}.")


def main():
    print("Demonstrating runtime injection of a manifold absent from 87Rb.yaml:", MISSING_TERM_SYMBOL)

    # 0. Baseline: without a provider, requesting the missing manifold raises (the pre-existing behaviour).
    try:
        build_atom(provider=None)   # data_provider=None -> no injection
    except ism.ionsim_error.IonSimError as error:
        print("\n[baseline] As expected, with no provider the missing manifold raises:")
        print("  ", str(error).split('. ')[0], "...")

    # 1. Mock provider: always available, shows the provider contract.
    atom_mock = build_atom(provider=MockRydbergProvider())
    show(atom_mock, "MockRydbergProvider (no third-party dependency)")

    # 2. Real ARC provider: compute the manifold from physics, if ARC is installed.
    try:
        arc_provider = ArcDataProvider(temperature=300., include_levels_up_to=70,
                                       decay_branches={'87Rb': [('S1/2', (5, 0, 0.5))]})
        atom_arc = build_atom(provider=arc_provider)
        show(atom_arc, "ArcDataProvider (computed from ARC)")

        # Bonus: a dynamics parameter (a blackbody-radiation transfer rate) straight from ARC, kept separate from
        # level data. 53S1/2 -> 53P3/2 is an E1-allowed BBR redistribution channel.
        rate = arc_provider.transition_rate('87Rb', lower=(53, 0, 0.5), upper=(53, 1, 1.5))
        print(f"\n  ARC transition rate 53S1/2 -> 53P3/2 at 300 K: {rate:.3e} /s")

        # Bonus: freeze the ARC-derived manifold to a YAML block you could paste into 87Rb.yaml.
        print("\n  YAML you could paste into 87Rb.yaml to make this permanent (no ARC needed afterwards):")
        print(arc_provider.to_yaml('87Rb', [MISSING_TERM_SYMBOL]))
    except ism.ionsim_error.IonSimError as error:
        print("\n[ARC] Skipping the ArcDataProvider demo:")
        print("  ", error)


if __name__ == '__main__':
    main()