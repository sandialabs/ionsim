#***************************************************************************************************
# Copyright 2026 National Technology & Engineering Solutions of Sandia, LLC (NTESS).
# Under the terms of Contract DE-NA0003525 with NTESS, the U.S. Government retains certain rights
# in this software.
# Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except
# in compliance with the License. You may obtain a copy of the License at
# http://www.apache.org/licenses/LICENSE-2.0 or in the LICENSE.md file in the root IonSim directory.
#***************************************************************************************************

import importlib.util
import unittest

import numpy as np

from ionsim.degree_of_freedom import AtomicStructure
from ionsim.atomic_data_providers import (AtomicDataProvider, ArcDataProvider, arc_transition_rate,
                                          _parse_term_symbol, _validate_manifold_dict)
from ionsim.ionsim_error import IonSimError

_ARC_INSTALLED = importlib.util.find_spec('arc') is not None


def _canned_53P32():
    """ A valid YAML-schema manifold dict for 87Rb 53 P3/2 (representative numbers). """
    return {
        'term_symbol': '53 P3/2',
        'coupling_scheme': 'ls',
        'fine_energy': 1009.9e12,
        'hyperfine_A': 1.0e3,
        'lifetime': 1.0e-4,
        'n': 53,
        's': 0.5,
        'branching_ratios': {'S1/2': 1.0},
    }


class _CannedProvider(AtomicDataProvider):
    """ Returns a canned 53 P3/2 for 87Rb, counting calls so idempotency/non-duplication can be asserted. """
    def __init__(self, entry=None):
        self.entry = entry if entry is not None else _canned_53P32()
        self.calls = []

    def get_manifold(self, species, term_symbol):
        self.calls.append((species, term_symbol))
        if species == '87Rb' and term_symbol == self.entry['term_symbol']:
            return dict(self.entry)
        return None


class TestTermSymbolParsing(unittest.TestCase):
    def test_parse_with_and_without_space(self):
        self.assertEqual(_parse_term_symbol('53 P3/2'), (53, 1, 1.5))
        self.assertEqual(_parse_term_symbol('53P3/2'), (53, 1, 1.5))
        self.assertEqual(_parse_term_symbol('6 P3/2'), (6, 1, 1.5))
        self.assertEqual(_parse_term_symbol('53 S1/2'), (53, 0, 0.5))
        self.assertEqual(_parse_term_symbol('5 D5/2'), (5, 2, 2.5))

    def test_parse_rejects_garbage(self):
        with self.assertRaises(IonSimError):
            _parse_term_symbol('[3/2]1/2')   # no single s/p/d/f letter
        with self.assertRaises(IonSimError):
            _parse_term_symbol('PP3/2')      # two orbital letters


class TestManifoldValidation(unittest.TestCase):
    def test_valid_entry_passes(self):
        entry = _canned_53P32()
        self.assertIs(_validate_manifold_dict(entry, '53 P3/2'), entry)

    def test_missing_required_key_raises(self):
        entry = _canned_53P32()
        del entry['fine_energy']
        with self.assertRaises(IonSimError):
            _validate_manifold_dict(entry, '53 P3/2')

    def test_unknown_key_raises(self):
        entry = _canned_53P32()
        entry['not_a_real_key'] = 1
        with self.assertRaises(IonSimError):
            _validate_manifold_dict(entry, '53 P3/2')

    def test_term_symbol_mismatch_raises(self):
        with self.assertRaises(IonSimError):
            _validate_manifold_dict(_canned_53P32(), '53 P1/2')


class TestDefaultUnchanged(unittest.TestCase):
    """ Without a provider the behaviour is identical to before: a missing manifold raises. """
    def test_missing_term_symbol_raises_without_provider(self):
        with self.assertRaises(IonSimError) as context:
            AtomicStructure.from_species('87Rb', term_symbols=['S1/2', '53 P3/2'])
        self.assertIn('53 P3/2', str(context.exception))

    def test_shipped_build_still_works(self):
        atom = AtomicStructure.from_species('87Rb', term_symbols=['53 S1/2'])
        self.assertEqual(atom.energy_levels[0].term_symbol, '53 S1/2')


class TestProviderInjection(unittest.TestCase):
    def test_inject_via_term_symbols(self):
        provider = _CannedProvider()
        atom = AtomicStructure.from_species('87Rb', term_symbols=['S1/2', '53 P3/2'], data_provider=provider)
        term_symbols = {level.term_symbol for level in atom.energy_levels}
        self.assertIn('53 P3/2', term_symbols)
        self.assertIn(('87Rb', '53 P3/2'), provider.calls)

    def test_inject_via_quantum_numbers(self):
        provider = _CannedProvider()
        quantum_numbers = [
            {'n': 5, 'l': 0, 'j': 0.5, 'f': 1, 'mf': 0},
            {'n': 53, 'l': 1, 'j': 1.5, 'mj': 1.5, 'mi': -0.5},   # 53 P3/2, identified by (n, l, j)
        ]
        atom = AtomicStructure.from_species('87Rb', term_symbols=['S1/2', '53 P3/2'],
                                            quantum_numbers=quantum_numbers, magnetic_field=8.5,
                                            data_provider=provider)
        term_symbols = {level.term_symbol for level in atom.energy_levels}
        self.assertIn('53 P3/2', term_symbols)

    def test_fine_energy_converted_to_rad_per_s(self):
        provider = _CannedProvider()
        atom = AtomicStructure.from_species('87Rb', term_symbols=['S1/2', '53 P3/2'], data_provider=provider)
        injected = next(l for l in atom.energy_levels if l.term_symbol == '53 P3/2')
        # fine_energy is given in Hz; built levels carry rad/s. The 53P3/2 fine_energy is the manifold origin, so the
        # lowest sublevel energy is close to 2*pi*fine_energy (Zeeman/HFS shifts are tiny by comparison).
        self.assertAlmostEqual(injected.energy / (2 * np.pi * _canned_53P32()['fine_energy']), 1.0, places=4)

    def test_provider_not_consulted_for_shipped_manifold(self):
        provider = _CannedProvider()
        AtomicStructure.from_species('87Rb', term_symbols=['S1/2', '53 S1/2'], data_provider=provider)
        # 53 S1/2 is shipped, so the provider should never be asked for it (nor for S1/2).
        self.assertNotIn(('87Rb', '53 S1/2'), provider.calls)
        self.assertNotIn(('87Rb', 'S1/2'), provider.calls)

    def test_provider_that_returns_none_leaves_missing_error(self):
        class NoneProvider(AtomicDataProvider):
            def get_manifold(self, species, term_symbol):
                return None
        with self.assertRaises(IonSimError):
            AtomicStructure.from_species('87Rb', term_symbols=['S1/2', '53 P3/2'], data_provider=NoneProvider())


class TestArcNotInstalledPath(unittest.TestCase):
    @unittest.skipIf(_ARC_INSTALLED, "ARC is installed; this tests the not-installed error path.")
    def test_use_arc_without_arc_raises_actionable_error(self):
        with self.assertRaises(IonSimError) as context:
            AtomicStructure.from_species('87Rb', term_symbols=['S1/2', '53 P3/2'], use_arc=True)
        self.assertIn('ARC', str(context.exception))

    def test_unsupported_species_not_consulted(self):
        # ArcDataProvider.get_manifold returns None (does not raise) for a species it has no ARC mapping for, so the
        # normal missing-manifold error path is preserved. Uses 171Yb+ (not an alkali in the ARC map).
        provider = ArcDataProvider()
        self.assertIsNone(provider.get_manifold('171Yb+', 'F7/2'))


@unittest.skipUnless(_ARC_INSTALLED, "ARC (Alkali Rydberg Calculator) is not installed.")
class TestArcIntegration(unittest.TestCase):
    """ Real ARC calls; only run when ARC is available. """
    def test_arc_builds_53P32(self):
        provider = ArcDataProvider(temperature=300., include_levels_up_to=70,
                                   decay_branches={'87Rb': [('S1/2', (5, 0, 0.5))]})
        entry = provider.get_manifold('87Rb', '53 P3/2')
        self.assertIsNotNone(entry)
        self.assertEqual(entry['term_symbol'], '53 P3/2')
        self.assertEqual(entry['n'], 53)
        self.assertGreater(entry['fine_energy'], 1000e12)      # ~1010 THz above 5S1/2
        self.assertLess(entry['fine_energy'], 1020e12)
        self.assertGreater(entry['lifetime'], 0.)
        self.assertIn('S1/2', entry['branching_ratios'])

    def test_arc_transition_rate_helper(self):
        rate = arc_transition_rate('87Rb', lower=(53, 0, 0.5), upper=(53, 1, 1.5), temperature=300.)
        self.assertGreater(rate, 0.)

    def test_from_species_with_arc(self):
        atom = AtomicStructure.from_species(
            '87Rb', term_symbols=['S1/2', '53 S1/2', '53 P3/2'],
            quantum_numbers=[{'n': 5, 'l': 0, 'j': 0.5, 'f': 1, 'mf': 0},
                             {'n': 53, 'l': 1, 'j': 1.5, 'mj': 1.5, 'mi': -0.5}],
            magnetic_field=8.5,
            data_provider=ArcDataProvider(temperature=300., include_levels_up_to=70))
        self.assertIn('53 P3/2', {l.term_symbol for l in atom.energy_levels})


if __name__ == '__main__':
    unittest.main()