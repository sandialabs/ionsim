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

# Keys accepted in each quantum-number dictionary passed to AtomicStructure.from_species(quantum_numbers=...).
# Structural keys identify the manifold (config-file level); projection keys identify the state within it.
STRUCTURAL_KEYS = {'n', 'l', 's', 'j', 'k', 'j1', 'l2', 's2'}
PROJECTION_KEYS = {'f', 'mf', 'mj', 'mi', 'ml', 'ms'}
ALLOWED_QUANTUM_NUMBER_KEYS = STRUCTURAL_KEYS | PROJECTION_KEYS | {'i'}

# Keys that make up one manifold entry in a species YAML config (atomic_config_data/<species>.yaml), consumed by
# AtomicStructure.get_fine_data. Shared here so a runtime data provider (see atomic_data_providers.py) emits exactly
# the schema the YAML parser expects and the two cannot drift apart.
#   term_symbol      : str, e.g. '53 S1/2'      (required; used to compute j and l)
#   coupling_scheme  : 'ls' or 'j1l2'            (required)
#   fine_energy      : Hz, referenced to the ground manifold (= 0)   (required)
#   hyperfine_A      : Hz                         (required, numeric)
#   hyperfine_B      : Hz                         (optional)
#   lifetime         : s                          (optional; required to model spontaneous emission)
#   n                : principal quantum number   (required for LS levels)
#   s                : electron spin (0.5)        (required for LS levels)
#   branching_ratios : {ground_term_symbol: fraction}  (optional; needed by DissipatorSpontaneousEmission)
#   reduced_dipole_matrix_elements : {term_symbol: value in e*a0}    (optional)
MANIFOLD_REQUIRED_KEYS = {'term_symbol', 'coupling_scheme', 'fine_energy', 'hyperfine_A'}
MANIFOLD_OPTIONAL_KEYS = {'hyperfine_B', 'lifetime', 'n', 's', 'branching_ratios', 'reduced_dipole_matrix_elements', 'gj',
                          'j1', 'l2', 's2', 'provenance'}
MANIFOLD_SCHEMA_KEYS = MANIFOLD_REQUIRED_KEYS | MANIFOLD_OPTIONAL_KEYS

