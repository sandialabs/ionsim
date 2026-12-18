#***************************************************************************************************
# Copyright 2026 National Technology & Engineering Solutions of Sandia, LLC (NTESS).
# Under the terms of Contract DE-NA0003525 with NTESS, the U.S. Government retains certain rights
# in this software.
# Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except
# in compliance with the License. You may obtain a copy of the License at
# http://www.apache.org/licenses/LICENSE-2.0 or in the LICENSE.md file in the root IonSim directory.
#***************************************************************************************************

import numpy as np
from dataclasses import dataclass
from functools import partial, wraps
from typing import Any, Callable
import inspect

from ionsim.custom_math import trapezoid_weights, weighted_sum
from ionsim.custom_types import Vector
from ionsim.ionsim_error import IonSimError
from ionsim.config import NUMERICAL_EQUIVALENCE_THRESHOLD

def _gaussian(x: float, standard_deviation: float, mean: float = 0):
    """A normalized Gaussian function."""
    sigma = standard_deviation
    norm = 1/np.sqrt(2*np.pi*sigma**2)
    return norm * np.exp(-(x-mean)**2/(2*sigma**2))

def _exponential(x: float, decay_constant: float, mean: float = 0):
    """A normalized decaying exponential function."""
    tau = decay_constant
    norm = 1/(2*tau)
    return norm * np.exp(-abs(x-mean)/tau)

def _box(x: float, half_width: float, mean: float = 0):
    """A normalized contant function with a cutoff."""
    x0 = half_width
    norm = 1/(2*x0)
    if abs(x-mean) <= x0:
        return norm
    else:
        return 0.0

_PROBABILITY_DENSITY_FUNCTIONS = {
    'gaussian': _gaussian,
    'exponential': _exponential,
    'box': _box,
}

@dataclass(frozen=True, eq=False)
class Noise:
    """A quasi-static fluctuation of a function parameter with a particular probability density function.

        - parameter_name: the fluctuating function parameter.
        - probability_density_function: pdf(x) of the displacement x of the parameter. To make parameters of the distribution
            variable, build the noise with from_named_pdf or from_custom_pdf, which store the pdf as
            functools.partial(pdf, **pdf_parameters); probability_density(x, **pdf_parameters) evaluates it at other values. 
        - domain_arguments: quadrature grid of displacements, in units of the domain scale parameter if one is set.
        - domain_scale_parameter: optional pdf parameter (such as 'standard_deviation') that domain_arguments are in units of, so
            that the grid scales with the distribution's width as the width is varied. If None, domain_arguments are absolute
            displacements.

        Realizations: the grid defines a finite set of noise realizations, the displacements x_k (displacements()) with
        weights w_k (quadrature_weights()) proportional to pdf(x_k) times the trapezoid-rule weights of the grid and normalized
        to sum to 1 (so a grid that truncates the distribution represents the distribution conditioned on the grid's range).
        average_function(f) is the noise average sum_k w_k f(x_k), which approximates the integral of pdf(x) f(x) dx.
    """
    parameter_name: str
    probability_density_function: Callable
    domain_arguments: Vector
    domain_scale_parameter: str | None = None

    def __post_init__(self):
        if self.domain_scale_parameter is not None and self.domain_scale_parameter not in self.pdf_parameters:
            raise IonSimError(f"Domain_scale_parameter {self.domain_scale_parameter!r} must be one of the pdf parameters "
                              f"{list(self.pdf_parameters)} (keyword arguments of a functools.partial pdf).")

    @classmethod
    def from_named_pdf(cls, parameter_name: str, pdf_name: str, pdf_parameters: dict[str, float],
            domain_arguments: Vector, domain_scale_parameter: str | None = None):
        """ Build noise for a function parameter from the name of its probability density function. The pdf parameters given are variable."""
        if pdf_name not in _PROBABILITY_DENSITY_FUNCTIONS:
            raise IonSimError(f"Unknown pdf {pdf_name!r}; available: {list(_PROBABILITY_DENSITY_FUNCTIONS)}.")
        return cls.from_custom_pdf(parameter_name, _PROBABILITY_DENSITY_FUNCTIONS[pdf_name], pdf_parameters, domain_arguments,
                                   domain_scale_parameter)

    @classmethod
    def from_custom_pdf(cls, parameter_name: str, pdf: Callable, pdf_parameters: dict[str, float], domain_arguments: Vector,
            domain_scale_parameter: str | None = None):
        """ Build noise from a probability density function pdf(x, **pdf_parameters) of the displacement x and named
            parameters, e.g.
                def two_sided(x, width, center=0.05):
                    ...
                Noise.from_custom_pdf('theta', two_sided, {'width': 0.01}, np.linspace(-6, 6, 41), domain_scale_parameter='width')

            The pdf parameters given are variable while the pdf's other arguments stay at their defaults."""
        try:
            inspect.signature(pdf).bind_partial(None, **pdf_parameters)
        except TypeError as error:
            raise IonSimError(f"pdf_parameters {list(pdf_parameters)} must be keyword arguments of the pdf {pdf!r}, after the "
                              f"displacement x: {error}.") from None
        return cls(parameter_name, partial(pdf, **pdf_parameters), domain_arguments, domain_scale_parameter)

    @property
    def pdf_parameters(self) -> dict[str, float]:
        """{name: value} of the variable pdf parameters: the keyword arguments of a functools.partial pdf ({} otherwise)."""
        pdf = self.probability_density_function
        return dict(pdf.keywords) if isinstance(pdf, partial) else {}

    def argument_name(self, pdf_parameter: str) -> str:
        """Name of a pdf parameter as an argument of a function that varies it, e.g. 'theta_noise_standard_deviation'."""
        return f"{self.parameter_name}_noise_{pdf_parameter}"

    def _check_pdf_parameters(self, pdf_parameters: dict):
        unknown = set(pdf_parameters) - set(self.pdf_parameters)
        if unknown:
            raise IonSimError(f"Unknown pdf parameter(s) {sorted(unknown)}; the variable pdf parameters are "
                              f"{list(self.pdf_parameters)} (keyword arguments of a functools.partial pdf).")

    def probability_density(self, x: float, **pdf_parameters) -> float:
        """Probability density of displacement x, optionally at other values of the pdf parameters."""
        if not pdf_parameters:
            return self.probability_density_function(x)
        self._check_pdf_parameters(pdf_parameters)
        pdf = self.probability_density_function
        return pdf.func(x, *pdf.args, **{**pdf.keywords, **pdf_parameters})

    def displacements(self, **pdf_parameters) -> np.ndarray:
        """Quadrature grid of displacements x_k: domain_arguments, times the domain scale parameter's value if one is set,
            optionally at other values of the pdf parameters."""
        self._check_pdf_parameters(pdf_parameters)
        xs = np.asarray(self.domain_arguments, dtype=float)
        if self.domain_scale_parameter is None:
            return xs
        scale = {**self.pdf_parameters, **pdf_parameters}[self.domain_scale_parameter]
        if not np.isfinite(scale) or scale <= 0.:
            raise IonSimError(f"The domain scale {self.domain_scale_parameter!r} must be positive and finite; received {scale}. ")
        return scale * xs

    def quadrature_weights(self, **pdf_parameters) -> np.ndarray:
        """ Weights w_k such that sum_k w_k f(x_k) is the estimate of the integral of p(x) f(x) over the
                displacements x_k (displacements()), where p is the probability density function, optionally at other values
                of the pdf parameters. Output weights are normalized. """
        xs = self.displacements(**pdf_parameters)
        weights = trapezoid_weights(xs)
        weights *= np.array([self.probability_density(x, **pdf_parameters) for x in xs], dtype=float)
        # Normalize weights (after including the density, so that they sum to 1):
        total = weights.sum()
        if not total > NUMERICAL_EQUIVALENCE_THRESHOLD:
            raise IonSimError('The probability density function of the noise is zero at every domain argument.')
        return weights / total

    def realizations(self, **pdf_parameters) -> tuple[np.ndarray, np.ndarray]:
        """The noise realizations: (displacements x_k, weights w_k), optionally at other values of the pdf parameters. The
            noise average of f is sum_k w_k f(x_k); for quasistatic noise, every gate of a circuit takes the same x_k in a shot."""
        return self.displacements(**pdf_parameters), self.quadrature_weights(**pdf_parameters)

    def average_function(self, function: Callable[[float], Any], **pdf_parameters) -> np.ndarray | float | complex:
        """ Average function(x) over the noisy variable x, sum_k w_k function(x_k) optionally at other values of the pdf parameters.""" 
        xs, weights = self.realizations(**pdf_parameters)
        return weighted_sum(function, xs, weights)

    def add_noise_to_matrix_function(self, matrix_function: Callable):
        """Replace a function with one averaged over the noisy parameter."""
        @wraps(matrix_function)
        def wrapper(*args, **kwargs):
            # Locate the named parameter in the arguments, either
            # keyword or positional, so that we can change it later.
            sig = inspect.signature(matrix_function)
            bound = sig.bind(*args, **kwargs)
            bound.apply_defaults()
            if not self.parameter_name in bound.arguments:
                raise IonSimError(f"No parameter {self.parameter_name!r} in the function to add noise to.")

            base_value = bound.arguments[self.parameter_name]

            def call_noisy(x):
                noisy_value = base_value + x 
                bound.arguments[self.parameter_name] = noisy_value
                return matrix_function(*bound.args, **bound.kwargs)

            return self.average_function(call_noisy)
        return wrapper
