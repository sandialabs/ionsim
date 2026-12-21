#***************************************************************************************************
# Copyright 2026 National Technology & Engineering Solutions of Sandia, LLC (NTESS).
# Under the terms of Contract DE-NA0003525 with NTESS, the U.S. Government retains certain rights
# in this software.
# Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except
# in compliance with the License. You may obtain a copy of the License at
# http://www.apache.org/licenses/LICENSE-2.0 or in the LICENSE.md file in the root IonSim directory.
#***************************************************************************************************

NUMERICAL_EQUIVALENCE_THRESHOLD = 1e-12 # TODO: create configuration data files and load from there
NUMERICAL_ERROR_THRESHOLD = 1e-3 # 1e-4 # 1e-5 # 1e-6 # 1e-7
SMALLEST_ENERGY_SCALE = 1e-4 # rad./s
MAX_STATES_FOR_DEFAULT_LINDBLADIAN_EXPONENTIAL = 32 # largest basis for which Gate.from_lindbladian uses the matrix exponential by default
MAX_STATES_FOR_DEFAULT_HAMILTONIAN_EXPONENTIAL = 32 # largest basis for which Gate.from_hamiltonian uses the matrix exponential by default

# Frequencies (rad/s) closer than this times the largest frequency of a problem are numerically equal. Frequencies are
# built from sums of optical-scale numbers (~1e16 rad/s), whose floating-point error is a few rad/s; 1e-14 leaves a
# margin of ~10x above it while resolving beat notes down to ~10-100 rad/s.
RELATIVE_FREQUENCY_RESOLUTION = 1e-14

# Keys accepted in each quantum-number dictionary passed to AtomicStructure.from_species(quantum_numbers=...).
# Structural keys identify the manifold (config-file level); projection keys identify the state within it.
STRUCTURAL_KEYS = {'n', 'l', 's', 'j', 'k', 'j1', 'l2', 's2'}
PROJECTION_KEYS = {'f', 'mf', 'mj', 'mi', 'ml', 'ms'}
ALLOWED_QUANTUM_NUMBER_KEYS = STRUCTURAL_KEYS | PROJECTION_KEYS | {'i'}

