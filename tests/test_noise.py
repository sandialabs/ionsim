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
from scipy.sparse import csr_matrix

from ionsim.custom_math import trapz_for_matrix
from ionsim.ionsim_error import IonSimError
from ionsim.noise import Noise
from ionsim.testing import assert_array_close

class TestNoise(unittest.TestCase):

    def setUp(self):
        """Set up the necessary objects for testing."""
        self.dzs = np.linspace(-10, 10, 101)
        self.noise = Noise.from_named_pdf('z', 'gaussian', {'standard_deviation': 1, 'mean': 0}, self.dzs)

    def test_noise_creation(self):
        """Test the creation of noise from a named probability density function."""
        self.assertEqual(self.noise.parameter_name, 'z')
        self.assertEqual(self.noise.probability_density_function.__name__, 'pdf')
        self.assertTrue(np.allclose(self.noise.domain_arguments, self.dzs))

    def test_add_noise_to_matrix_function(self):
        """Test the addition of noise to a matrix function."""
        def f(z):
            return np.array([[1, 1], [1, 1]])

        noisy_f = self.noise.add_noise_to_matrix_function(f)

        # Test the noisy function at specific points
        zs = np.linspace(-1, 1, 3)
        # Check that the noisy function returns the same result as f(z)
        for z in zs:
            assert_array_close(noisy_f(z), f(z))

    def test_add_noise_to_matrix_function_matches_trapezoid(self):
        """A noisy matrix function equals the normalized trapezoid rule applied entrywise to p(x) f(z + x)."""
        a, b = np.array([[1, 2j], [0, 1]]), np.array([[0, 1], [1, 0]])
        def f(z):
            return np.cos(z) * a + np.sin(z) * b
        noisy_f = self.noise.add_noise_to_matrix_function(f)
        for z in (0., 0.7):
            with self.subTest(z=z):
                pdf = np.array([self.noise.probability_density_function(x) for x in self.dzs])
                expected = trapz_for_matrix(np.array([p * f(z + x) for p, x in zip(pdf, self.dzs)]), self.dzs)
                assert_array_close(noisy_f(z), expected / np.trapezoid(pdf, self.dzs))

    def test_quadrature_weights_match_normalized_trapezoid(self):
        """On a non-uniform grid, sum_k w_k f(x_k) equals the trapezoid rule for p(x) f(x), divided by that for p(x)."""
        xs = np.sort(np.random.default_rng(0).uniform(-3, 3, 30))
        noise = Noise.from_named_pdf('z', 'gaussian', {'standard_deviation': 1}, xs)
        f = np.cos(xs) + xs**2
        pdf = np.array([noise.probability_density_function(x) for x in xs])
        self.assertAlmostEqual(noise.quadrature_weights() @ f, np.trapezoid(pdf * f, xs) / np.trapezoid(pdf, xs), places=14)

    def test_quadrature_weights_are_normalized(self):
        """The weights sum to 1 for any grid width and truncation, so averaging a constant returns that constant."""
        cases = [('gaussian', {'standard_deviation': 1}, np.linspace(-4, 4, 41)),          # truncated at +/- 4 sigma
                 ('gaussian', {'standard_deviation': 0.01}, np.linspace(-0.05, 0.05, 21)),  # narrow grid
                 ('gaussian', {'standard_deviation': np.pi/10}, np.linspace(-np.pi, np.pi, 21)),
                 ('box', {'half_width': 2}, np.linspace(-3, 3, 13))]
        for pdf_name, pdf_parameters, xs in cases:
            with self.subTest(pdf=pdf_name, width=xs[-1] - xs[0]):
                noise = Noise.from_named_pdf('z', pdf_name, pdf_parameters, xs)
                self.assertAlmostEqual(noise.quadrature_weights().sum(), 1., places=14)
                assert_array_close(noise.average_matrix_function(lambda x: np.eye(2)), np.eye(2))

    def test_average_matches_trapz_for_matrix(self):
        """The average equals the normalized trapezoid rule applied entrywise, and is a complex array."""
        rng = np.random.default_rng(1)
        a, b = rng.normal(size=(3, 3)), rng.normal(size=(3, 3))
        def f(x):
            return a + x * b + x**2 * a @ b
        pdf = np.array([self.noise.probability_density_function(x) for x in self.dzs])
        expected = trapz_for_matrix(np.array([p * f(x) for p, x in zip(pdf, self.dzs)]), self.dzs)
        average = self.noise.average_matrix_function(f)
        assert_array_close(average, expected / np.trapezoid(pdf, self.dzs))
        self.assertEqual(average.dtype, complex)

    def test_average_skips_zero_weight_arguments(self):
        """Domain arguments where the probability density is zero are not evaluated."""
        noise = Noise.from_named_pdf('z', 'box', {'half_width': 1}, np.linspace(-3, 3, 13))
        evaluated = []
        def f(x):
            evaluated.append(x)
            return np.eye(2)
        noise.average_matrix_function(f)
        self.assertTrue(all(abs(x) <= 1 for x in evaluated))
        self.assertEqual(len(evaluated), 5)

    def test_average_sparse_input(self):
        sparse_noise = Noise.from_named_pdf('z', 'gaussian', {'standard_deviation': 1}, np.linspace(-3, 3, 7))
        average = sparse_noise.average_matrix_function(lambda x: csr_matrix(np.eye(2) * x**2))
        self.assertIsInstance(average, np.ndarray)
        assert_array_close(average, sparse_noise.average_matrix_function(lambda x: np.eye(2) * x**2))

    def test_errors(self):
        cases = [
            ('one domain argument', 'gaussian', {'standard_deviation': 1}, [0.]),
            ('decreasing domain arguments', 'gaussian', {'standard_deviation': 1}, [1., 0., -1.]),
            ('repeated domain arguments', 'gaussian', {'standard_deviation': 1}, [-1., 0., 0., 1.]),
            ('zero density everywhere', 'box', {'half_width': 0.1}, [-1., 1.]),
        ]
        for label, pdf_name, pdf_parameters, xs in cases:
            with self.subTest(label):
                noise = Noise.from_named_pdf('z', pdf_name, pdf_parameters, xs)
                with self.assertRaises(IonSimError):
                    noise.average_matrix_function(lambda x: np.eye(2))

if __name__ == '__main__':
    unittest.main()
