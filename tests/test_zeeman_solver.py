#***************************************************************************************************
# Copyright 2026 National Technology & Engineering Solutions of Sandia, LLC (NTESS).
# Under the terms of Contract DE-NA0003525 with NTESS, the U.S. Government retains certain rights
# in this software.
# Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except
# in compliance with the License. You may obtain a copy of the License at
# http://www.apache.org/licenses/LICENSE-2.0 or in the LICENSE.md file in the root IonSim directory.
#***************************************************************************************************

import unittest
import numpy as np
from scipy.linalg import expm
from ionsim.zeeman_solver import ZeemanHyperfineSolver 
from ionsim.testing import assert_array_close
from ionsim.degree_of_freedom import AtomicStructure

class TestZeemanSolver(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        """Set up the necessary objects for testing."""
        # Set up tests with a list of dictionaries: 
        cls.test_cases = [
            {
                'test_name' : '87Rb',
                'J' : 0.5, 
                'I' : 1.5, 
                'L' : 0,
                'S' : 0.5,
                'hyperfine_A' : 3417.34 * 1E-3, # GHz
                'hyperfine_B' : None,  
                'mass' : 86.909, #daltons 
                'gI' : -0.0009951414,
                'Z' : 37, 
                'frequency units' : 'GHz',
                'approximation' : None,
                'magnetic moment' : None
            },
            {
                'test_name' : '171Yb',
                'J' : 0.0, 
                'I' : 0.5, 
                'L' : 0,
                'S' : 0.0,
                'hyperfine_A' : 0., # 
                'hyperfine_B' : None, 
                'mass' : 170.936323, #daltons 
                'gI' : None,
                'Z' : 70, 
                'frequency units' : 'kHz',
                'approximation' : 'weak field',
                'magnetic moment' : 0.4919
            }
        ]
        cls.solvers = {
            case['test_name'] : ZeemanHyperfineSolver(
                case['I'], case['J'], case['L'], case['S'], case['hyperfine_A'], case['hyperfine_B'], case['mass'], z = case['Z'], nuclear_moment = case['magnetic moment'],
                gi = case['gI'], freq_units = case['frequency units'], approximation = case['approximation'])
                for case in cls.test_cases
            }

        # Use AtomicStructure from_species()  
        cls.Yb = AtomicStructure.from_species(species='171Yb', term_symbols=['S0'], level_names=['S0,1/2,1/2', 'S0,1/2,-1/2'], magnetic_field = 400.) 
        cls.Rb87 = AtomicStructure.from_species(species='87Rb', term_symbols=['S1/2'], level_names=['S1/2,1,0', 'S1/2,2,0'], magnetic_field = 0.005) 
        cls.Rb87_P32 = AtomicStructure.from_species(species='87Rb', term_symbols=['P3/2'], level_names=['P3/2,1,0', 'P3/2,2,0'], magnetic_field = 5.0) 

    def test_explicit_zeeman_solvers(self):
        # Test functionality when using explicit construction of Zeeman Solver objects for each test case. 
        # Create tests for each solver. Each atom case has a list of tests:  
        tests = {case['test_name'] : [] for case in self.test_cases}

        # For magnetic field strength, verify energy shift for a state: 
        tests['87Rb'].append({'Magnetic field' : 2000, # Gauss
                'state type' : 'hyperfine',
                'F,mF' : (1,1.0),
                'Zeeman shift' : -6.253586054112444  
            })

        tests['87Rb'].append({'Magnetic field' : 2000, # Gauss
            'state type' : 'high field',
            'mJ,mI' : (0.5, 1.5),
            'Zeeman shift' : 5.361322
        })

        tests['171Yb'].append({'Magnetic field' : 400, # Gauss
                'state type' : 'hyperfine',
                'F,mF' : (0.5,-0.5),
                'Zeeman shift' : 149.98214416459987 # kHz
            })    

        tests['171Yb'].append({'Magnetic field' : 400, # Gauss
                'state type' : 'hyperfine',
                'F,mF' : (0.5,0.5),
                'Zeeman shift' : -149.98214416459987 # kHz
            })        

        # Loop through each solver and loop through each tests
        for name, solver in (self.solvers).items():
            test_list = tests[name] 
            for test in test_list:
                shifts, eigenvecs = solver.solve_at_field(test['Magnetic field'])
                if test['state type'] == 'hyperfine':
                    f, mF = test['F,mF']
                    calculated_value = solver.get_state_energy(shifts, eigenvecs, f = f, mf = mF)
                else:
                    mj, mi = test['mJ,mI']
                    calculated_value = solver.get_state_energy_from_mjmi_pair(shifts, eigenvecs, mj = mj, mi = mi)

                self.assertAlmostEqual(calculated_value, test['Zeeman shift'], places=6) 

    def test_labels_follow_states_from_zero_field(self):
        """ The labels |F, mF> are exact at zero field, where states with different mF are degenerate, and each stays on one eigenstate as
            the field mixes F completely. (87Rb 6P3/2; the F with the largest weight is not a usable label here from 100 G.) """
        solver = ZeemanHyperfineSolver(1.5, 1.5, 1, 0.5, 27700823.1192, None, 86.909, z=37, gi=-0.0009951414)
        result = solver.compute_zeeman_splitting(np.array([0., *np.geomspace(1., 1000., 40)]))
        expected_labels = [(f, mf) for f in range(4) for mf in range(-f, f + 1)]
        previous = None
        for energies, eigenvectors, f, mf in zip(result['energies'], result['eigenvectors'], result['f'], result['mf']):
            order = np.lexsort((mf, f))
            self.assertEqual(list(zip(f[order], mf[order])), expected_labels)
            states = eigenvectors[:, order]
            if previous is None:
                zero_field_energies = [solver.hyperfine_energy_shift(f).magnitude for f, _ in expected_labels]
                np.testing.assert_allclose(energies[order], zero_field_energies, atol=1.)
            else:
                self.assertGreater(np.min(np.abs(np.sum(states * previous, axis=0))), 0.9)
            previous = states

    def test_weak_field_approximation_in_atomic_structure(self):
        """ The weak-field approximation agrees with the exact solver at low field (87Rb 5S1/2 at 0.01 G; quadratic shifts < 0.1 Hz). """
        exact, weak = (AtomicStructure.from_species(species='87Rb', term_symbols=['S1/2'], magnetic_field=0.01, **options).energy_levels
                       for options in ({}, {'approximation': 'weak field'}))
        for level, weak_level in zip(exact, weak):
            self.assertAlmostEqual(level.external_energy_shift, weak_level.external_energy_shift, delta=2 * np.pi * 0.1)
            self.assertIsNone(weak_level.eigenstate_components)

    def test_AtomicStructure_ZeemanShift(self): 
        """Test the Zeemaen shift functionality within AtomicStructure class."""
        expected_frequency = 149.98214416459987*2. # kHz
        qubit_frequency = self.Yb.energy_levels[1].energy - self.Yb.energy_levels[0].energy
        qubit_frequency /= (2.* np.pi) # convert from rad/s to Hz 
        self.assertAlmostEqual(expected_frequency, np.abs(qubit_frequency)*1E-3, places=6)

    def test_Rb_AtomicStructure_ZeemanShift(self): 
        """Test the Zeemaen shift functionality within AtomicSpin class."""
        expected_frequency = 6.8346826166557095 # GHz
        qubit_frequency = self.Rb87.energy_levels[1].energy - self.Rb87.energy_levels[0].energy
        qubit_frequency /= (2.* np.pi) # convert from rad/s to Hz 
        qubit_frequency *= 1E-9 # convert to GHz  
        self.assertAlmostEqual(expected_frequency, np.abs(qubit_frequency), places=7)

    def test_Rb_Hyperfine_Shift(self): 
        """Test the Zeemaen shift functionality within AtomicSpin class."""
        expected_frequency = 0.15619727909004 # GHz
        qubit_frequency = self.Rb87_P32.energy_levels[1].energy - self.Rb87_P32.energy_levels[0].energy
        qubit_frequency /= (2.* np.pi) # convert from rad/s to Hz 
        qubit_frequency *= 1E-9 # convert to GHz  
        self.assertAlmostEqual(expected_frequency, np.abs(qubit_frequency), places=7)

if __name__ == '__main__':
    unittest.main()
