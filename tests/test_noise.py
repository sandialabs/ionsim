#***************************************************************************************************
# Copyright 2026 National Technology & Engineering Solutions of Sandia, LLC (NTESS).
# Under the terms of Contract DE-NA0003525 with NTESS, the U.S. Government retains certain rights
# in this software.
# Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except
# in compliance with the License. You may obtain a copy of the License at
# http://www.apache.org/licenses/LICENSE-2.0 or in the LICENSE.md file in the root IonSim directory.
#***************************************************************************************************

import unittest
from functools import partial

import numpy as np

from ionsim.custom_math import trapz_for_matrix
from ionsim.ionsim_error import IonSimError
from ionsim.noise import Noise, _gaussian
from ionsim.testing import assert_array_close

def realizations(noise, **pdf_parameters):
    """ (quadrature points, quadrature weights) of a noise at the same pdf parameters """
    return noise.quadrature_points(**pdf_parameters), noise.quadrature_weights(**pdf_parameters)


class TestNoise(unittest.TestCase):

    def setUp(self):
        """Set up the necessary objects for testing."""
        self.dzs = np.linspace(-10, 10, 101)
        self.noise = Noise.from_named_pdf('z', 'gaussian', {'standard_deviation': 1, 'mean': 0}, self.dzs)

    def test_noise_creation(self):
        """Test the creation of noise from a named probability density function."""
        self.assertEqual(self.noise.parameter_name, 'z')
        # the named pdf with its parameters bound by keyword (functools.partial), callable as pdf(x)
        self.assertEqual(self.noise.pdf_parameters, {'standard_deviation': 1, 'mean': 0})
        self.assertAlmostEqual(self.noise.probability_density_function(0.5), np.exp(-0.125) / np.sqrt(2*np.pi), places=15)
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

    def test_pdf_parameters(self):
        """ The distribution's parameters are stored and can be varied """
        self.assertEqual(self.noise.pdf_parameters, {'standard_deviation': 1, 'mean': 0})
        # density with a different standard deviation
        sigma = 2.
        expected = np.exp(-0.5**2/(2*sigma**2)) / np.sqrt(2*np.pi*sigma**2)
        self.assertAlmostEqual(self.noise.probability_density(0.5, standard_deviation=sigma), expected, places=14)
        self.assertEqual(self.noise.probability_density(0.5), self.noise.probability_density_function(0.5))
        with self.assertRaises(IonSimError):
            self.noise.probability_density(0.5, width=2.)

    def test_average_function_with_pdf_parameters(self):
        """ Noise average by the trapezoid rule on the (optionally scaled) grid, at other values of the pdf parameters """
        # <x^2> of a Gaussian is the variance
        self.assertAlmostEqual(self.noise.average_function(lambda x: np.array([[x**2]]))[0, 0], 1., places=6)
        self.assertAlmostEqual(self.noise.average_function(lambda x: np.array([[x**2]]), standard_deviation=1.5)[0, 0], 1.5**2, places=4)

        # A grid in units of the standard deviation follows the distribution's width
        scaled = Noise.from_named_pdf('z', 'gaussian', {'standard_deviation': 0.01}, np.linspace(-8, 8, 161),
                                      domain_unit_parameter='standard_deviation')
        np.testing.assert_allclose(scaled.quadrature_points(), 0.01*np.linspace(-8, 8, 161))
        for sigma in [0.01, 1e-4, 3.]:
            self.assertAlmostEqual(scaled.average_function(lambda x: np.array([[1.]]), standard_deviation=sigma)[0, 0], 1., places=10)
            # places=9: weighted_sum skips weights below 1e-12 (the tails beyond ~7 sigma), which moves <x^2> by ~2e-10
            self.assertAlmostEqual(scaled.average_function(lambda x: np.array([[x**2]]), standard_deviation=sigma)[0, 0] / sigma**2, 1., places=9)
        with self.assertRaises(IonSimError):        # the scale must be a pdf parameter
            Noise.from_named_pdf('z', 'gaussian', {'standard_deviation': 1.}, self.dzs, domain_unit_parameter='width')
        with self.assertRaises(IonSimError):        # ... with a positive value
            scaled.quadrature_points(standard_deviation=0.)

    def test_custom_pdf(self):
        """ from_custom_pdf: the given pdf parameters are variable, the pdf's other arguments stay at their defaults; the
            realizations match the equivalent named pdf """
        def two_sided(x, width, center=0.):
            return 0.5 * (_gaussian(x, width, -center) + _gaussian(x, width, center))
        grid = np.linspace(-6, 6, 25)
        noise = Noise.from_custom_pdf('z', two_sided, {'width': 0.2}, grid, domain_unit_parameter='width')
        self.assertEqual(noise.pdf_parameters, {'width': 0.2})             # center (not given) is fixed
        named = Noise.from_named_pdf('z', 'gaussian', {'standard_deviation': 0.2}, grid, domain_unit_parameter='standard_deviation')
        for a, b in zip(realizations(noise, width=0.3), realizations(named, standard_deviation=0.3)):
            np.testing.assert_allclose(a, b, rtol=1e-12)
        with self.assertRaises(IonSimError):        # a fixed argument cannot be varied
            noise.probability_density(0., center=1.)
        with self.assertRaises(IonSimError):        # pdf parameters must be arguments of the pdf
            Noise.from_custom_pdf('z', two_sided, {'sigma': 0.2}, grid)

        # Equivalent: the pdf given directly as functools.partial (what from_custom_pdf stores)
        direct = Noise('z', partial(two_sided, width=0.2), grid, domain_unit_parameter='width')
        for a, b in zip(realizations(direct, width=0.3), realizations(noise, width=0.3)):
            np.testing.assert_allclose(a, b, rtol=0)

    def test_unparameterized_pdf(self):
        """ Noise built from a plain pdf(x) has no variable distribution parameters """
        noise = Noise('z', lambda x: np.exp(-x**2/2)/np.sqrt(2*np.pi), self.dzs)
        self.assertEqual(noise.pdf_parameters, {})
        with self.assertRaises(IonSimError):
            noise.probability_density(0., standard_deviation=2.)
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
                assert_array_close(noise.average_function(lambda x: np.eye(2)), np.eye(2))

    def test_average_matches_trapz_for_matrix(self):
        """The average equals the normalized trapezoid rule applied entrywise, and a real function gives a real array."""
        rng = np.random.default_rng(1)
        a, b = rng.normal(size=(3, 3)), rng.normal(size=(3, 3))
        def f(x):
            return a + x * b + x**2 * a @ b
        pdf = np.array([self.noise.probability_density_function(x) for x in self.dzs])
        expected = trapz_for_matrix(np.array([p * f(x) for p, x in zip(pdf, self.dzs)]), self.dzs)
        average = self.noise.average_function(f)
        assert_array_close(average, expected / np.trapezoid(pdf, self.dzs))
        self.assertEqual(average.dtype, float)

    def test_average_function_of_scalars(self):
        """Scalar functions average to plain numbers: the variance and the characteristic function of a Gaussian."""
        sigma = 0.2
        noise = Noise.from_named_pdf('z', 'gaussian', {'standard_deviation': sigma}, np.linspace(-8*sigma, 8*sigma, 401))
        variance = noise.average_function(lambda x: x**2)
        self.assertIs(type(variance), np.float64)
        self.assertAlmostEqual(variance, sigma**2, places=8)
        mean_phase = noise.average_function(lambda x: np.exp(1j * x))
        self.assertIs(type(mean_phase), np.complex128)
        self.assertAlmostEqual(mean_phase, np.exp(-sigma**2 / 2), places=8)

    def test_errors(self):
        # Grid checks are tested with custom_math.trapezoid_weights; here, that they reach users of Noise.
        cases = [
            ('decreasing domain arguments', 'gaussian', {'standard_deviation': 1}, [1., 0., -1.]),
            ('zero density everywhere', 'box', {'half_width': 0.1}, [-1., 1.]),
        ]
        for label, pdf_name, pdf_parameters, xs in cases:
            with self.subTest(label):
                noise = Noise.from_named_pdf('z', pdf_name, pdf_parameters, xs)
                with self.assertRaises(IonSimError):
                    noise.average_function(lambda x: np.eye(2))

if __name__ == '__main__':
    unittest.main()
