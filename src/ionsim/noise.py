#***************************************************************************************************
# Copyright 2026 National Technology & Engineering Solutions of Sandia, LLC (NTESS).
# Under the terms of Contract DE-NA0003525 with NTESS, the U.S. Government retains certain rights
# in this software.
# Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except
# in compliance with the License. You may obtain a copy of the License at
# http://www.apache.org/licenses/LICENSE-2.0 or in the LICENSE.md file in the root IonSim directory.
#***************************************************************************************************

from ionsim.custom_types import Matrix, Vector
from ionsim.ionsim_error import IonSimError

import numpy as np
from scipy.sparse import issparse
from dataclasses import dataclass
from functools import wraps
from typing import Any, Callable
import inspect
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
    """A quasi-static fluctuation of a function parameter with a particular probability density function."""
    parameter_name: str
    probability_density_function: Callable
    domain_arguments: Vector

    @classmethod
    def from_named_pdf(cls, parameter_name: str, pdf_name: str, pdf_parameters: dict[str, float],
            domain_arguments: Vector):
        """Build noise for a function parameter from the name of its probability density function."""
        def pdf(x):
            return _PROBABILITY_DENSITY_FUNCTIONS[pdf_name](x, **pdf_parameters)
        return cls(parameter_name, pdf, domain_arguments)

    def quadrature_weights(self) -> np.ndarray:
        """ Weights w_k such that sum_k w_k f(x_k) is the trapezoid-rule estimate of the integral of p(x) f(x) over the
                domain arguments x_k, where p is the probability density function. Weights are normalized. """
        domain_arguments = np.asarray(self.domain_arguments, dtype=float)
        if domain_arguments.ndim != 1 or len(domain_arguments) < 2:
            raise IonSimError(f'Noise needs at least two domain arguments to average over, got {self.domain_arguments}.')
        spacings = np.diff(domain_arguments)
        if np.any(spacings <= 0):
            raise IonSimError('The domain arguments of the noise must be strictly increasing.')
        weights = np.zeros(len(domain_arguments))
        weights[:-1] += spacings / 2
        weights[1:] += spacings / 2
        weights *= np.array([self.probability_density_function(x) for x in domain_arguments])
        # Normalize weights (after including the density, so that they sum to 1):
        total = weights.sum()
        if not total > NUMERICAL_EQUIVALENCE_THRESHOLD:
            raise IonSimError('The probability density function of the noise is zero at every domain argument.')
        return weights / total

    def average_matrix_function(self, matrix_function: Callable[[float], Matrix]) -> np.ndarray:
        """ Average matrix_function(delta) over the noise, sum_k w_k matrix_function(x_k), with the quadrature_weights w_k.

            Only a running sum and the current evaluation are held in memory, rather than one matrix per domain argument.
            Domain arguments with zero weight are not evaluated. Returns a dense complex array.
        """
        average = None
        for delta, weight in zip(self.domain_arguments, self.quadrature_weights()):
            if np.abs(weight) < NUMERICAL_EQUIVALENCE_THRESHOLD:
                continue
            value: Any = matrix_function(delta)  # dense or scipy.sparse
            if issparse(value):
                value = value.toarray()
            if average is None:
                average = np.array(weight * value, dtype=complex)
            else:
                average += weight * value
        if average is None:
            raise IonSimError('The probability density function of the noise is zero at every domain argument.')
        return average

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
                raise IonSimError(f"No paramter {self.parameter_name} in function to add noise to")

            base_value = bound.arguments[self.parameter_name]

            def call_noisy(delta):
                noisy_value = base_value + delta
                bound.arguments[self.parameter_name] = noisy_value
                return matrix_function(*bound.args, **bound.kwargs)

            return self.average_matrix_function(call_noisy)
        return wrapper
