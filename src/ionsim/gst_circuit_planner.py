import numpy as np
import re
import yaml 
from pathlib import Path 
from itertools import product
import inspect
import matplotlib.pyplot as plt
import warnings

from ionsim.state import State 
from ionsim.operators import Operator  
from ionsim.process import Circuit, Gate, Circuit_Process_Matrix_Function, GateProcessMatrixCache
from ionsim.custom_types import Matrix, Vector
from ionsim.custom_math import finite_difference_derivatives
from ionsim.config import NUMERICAL_EQUIVALENCE_THRESHOLD
from ionsim.gate_set_model import GateSetModel, CIRCUIT_NOISE
from ionsim.gst_circuit_parser import GstCircuit, GstGate, gst_gate_from_label
from ionsim.ionsim_error import IonSimError


FISHER_SYMMETRY_TOLERANCE = 1e-8   # largest relative asymmetry ||J - J^T||_F / ||J||_F (and imaginary part ||Im J||_F / ||J||_F)
                                   # of a Fisher information matrix treated as rounding error; roundoff is ~1e-15


def _check_real_and_symmetric(matrix: Matrix, tolerance: float | None = None) -> np.ndarray:
    """ The real part of a Fisher information matrix, after checking that its imaginary part and its asymmetry are rounding
        error: ||Im J||_F and ||J - J^T||_F at most tolerance (default FISHER_SYMMETRY_TOLERANCE) times ||J||_F. Raises an
        IonSimError otherwise. The norms are taken of J in units of the parameters' magnitudes (as passed by
        _scaled_pseudo_inverse), so the test does not depend on the parameters' units. """
    if tolerance is None:
        tolerance = FISHER_SYMMETRY_TOLERANCE
    matrix = np.asarray(matrix)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise IonSimError(f"Fisher information must be a square matrix, got shape {matrix.shape}.")
    norm = np.linalg.norm(matrix)
    if not np.isfinite(norm):
        raise IonSimError("Fisher information contains non-finite entries (nan or inf).")
    if norm == 0.:
        return np.zeros(matrix.shape)
    if np.iscomplexobj(matrix):
        imaginary = np.linalg.norm(matrix.imag) / norm
        if imaginary > tolerance:
            raise IonSimError(f"Fisher information has a relative imaginary part ||Im J|| / ||J|| = {imaginary:.2e} > {tolerance:.0e}; "
                              "it should be real.")
        matrix = matrix.real
    matrix = matrix.astype(float)
    asymmetry = np.linalg.norm(matrix - matrix.T) / norm
    if asymmetry > tolerance:
        raise IonSimError(f"Fisher information is not symmetric: ||J - J^T|| / ||J|| = {asymmetry:.2e} > {tolerance:.0e} "
                          "(J is the information in units of the parameters' magnitudes).")
    return matrix


def _scaled_pseudo_inverse(fisher_information: Matrix, theta: Vector, tolerance: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """ pseudo-inverse of the scaled Fisher information matrix J = I s s^T; I is the Fisher information matrix I, s_i = |theta_i| or 1 if theta_i = 0 
        Below the tolerance, eigenvalues correspond to undetermined direciton.""" 
    theta = np.asarray(theta, dtype=float)
    scale = np.where(theta != 0., np.abs(theta), 1.)
    # Compute scaled FI: 
    scaled = np.asarray(fisher_information) * np.outer(scale, scale)
    # Symmetrize the Fisher matrix (remove errors from roundoff / precision from finite differences and numerically small imaginary parts) 
    # Fisher information matrix should be symmetric by definition, so this is an acceptable approximation/approach to mitigate precision/numerical error.  
    scaled = _check_real_and_symmetric(scaled)
    scaled = (scaled + scaled.T) / 2.
    eigenvalues, eigenvectors = np.linalg.eigh(scaled)
    determined = eigenvalues > tolerance * max(eigenvalues.max(), 1e-300)
    # Get the pseudoinverse from the blocks that are determined (via tolerance threshold) 
    pseudo_inverse = (eigenvectors[:, determined] / eigenvalues[determined]) @ eigenvectors[:, determined].T
    undetermined = (eigenvectors[:, ~determined]**2).sum(axis=1) > 1e-6
    return pseudo_inverse, scale, undetermined


def cramer_rao_bounds(fisher_information: Matrix, theta: Vector, relative: bool=False, tolerance: float=1e-10) -> np.ndarray:
    """ Cramer-Rao bounds sqrt(diag(I^(-1))) on the standard deviations of the parameter estimates from a Fisher
        information matrix I (same parameter order); relative=True => divides the bounds by |theta_i| (nan if theta_i = 0).

        The information is scaled to units of each parameter's magnitude, J = I s s^T with s_i = |theta_i| (1 where theta_i =
        0), so that the determinacy test does not depend on the parameters' units. 

        Directions of J with eigenvalues below tolerance times the largest are not determined by the Fisher Information. 
        Undetermined parameters have a bound of nan; determined parameters have a bound of sqrt(diag(J^+)) s. 
    """
    theta = np.asarray(theta, dtype=float)
    pseudo_inverse, scale, undetermined = _scaled_pseudo_inverse(fisher_information, theta, tolerance)
    bounds = np.sqrt(np.clip(np.diag(pseudo_inverse), 0., None)) * scale
    bounds[undetermined] = np.nan
    if relative:
        # Replace bounds with bound/|theta| for relative; if theta = 0, put NaN
        # Suppress divide-by-zero errors since we handle them explicitly 
        with np.errstate(divide='ignore', invalid='ignore'):
            bounds = np.where(theta != 0., bounds / np.abs(theta), np.nan)
    return bounds


def information_shares(group_fisher_information: list[Matrix]) -> np.ndarray:
    """ Diagonal information share s_ig = (I_g)_ii / I_ii of each group g of circuits via I_g the group's Fisher information,
        about each parameter i. This represents the fraction of the information about theta_i that circuit group g carries if every
        other parameter were known (correlations ignored). Array (n_parameters, n_groups); nan where I_ii = 0. """
    groups = np.array([np.asarray(f, dtype=float) for f in group_fisher_information])
    diagonals = np.diagonal(groups, axis1=1, axis2=2).T                     # (n_parameters, n_groups)
    total = diagonals.sum(axis=1, keepdims=True)
    with np.errstate(divide='ignore', invalid='ignore'):
        return np.where(total > 0., diagonals / total, np.nan)


def information_weights(group_fisher_information: list[Matrix], theta: Vector, tolerance: float=1e-10) -> np.ndarray:
    """ Information weight of each group g of circuits for each parameter i, correlations with the other parameters included:

            w_ig = [I^-1 I_g I^-1]_ii / [I^-1]_ii ,     I = sum_g I_g

        To first order the estimate is theta_hat_i - theta_i = v_i^T sum_g S_g, with v_i = I^-1 e_i and S_g the score (gradient
        of the log-likelihood) of group g's data, independent between groups with Cov(S_g) = I_g. So Var(theta_hat_i) =
        sum_g v_i^T I_g v_i, and w_ig is the fraction of the variance of theta_hat_i due to the shot noise of group g's data:
        0 <= w_ig <= 1, sum_g w_ig = 1. Equivalently, w_ig is group g's share of the information along u_i = v_i / [I^-1]_ii,
        the change of theta_i by one unit with the other parameters compensating as well as possible (e_i minus its
        I-orthogonal projection onto the other parameters' directions); u_i^T I u_i = 1/[I^-1]_ii is the effective information.

        Unlike the diagonal share (information_shares), w does not depend on how the other parameters are defined (any
        reparameterization that keeps theta_i). It does not flag groups that matter only by determining correlated parameters
        precisely (their w can be ~0): information_dependences does. Array (n_parameters, n_groups); nan for parameters the
        total information does not determine (see cramer_rao_bounds for theta and tolerance, used for the scaling).
    """
    groups = [np.asarray(f, dtype=float) for f in group_fisher_information]
    pseudo_inverse, scale, undetermined = _scaled_pseudo_inverse(sum(groups), theta, tolerance)
    outer = np.outer(scale, scale)
    variances = np.diag(pseudo_inverse)
    weights = np.array([np.diag(pseudo_inverse @ (f * outer) @ pseudo_inverse) for f in groups]).T
    with np.errstate(divide='ignore', invalid='ignore'):
        weights = weights / variances[:, None]
    weights[undetermined] = np.nan
    return weights


def information_dependences(group_fisher_information: list[Matrix], theta: Vector, tolerance: float=1e-10) -> np.ndarray:
    """ Dependence of each parameter i on each group g of circuits: the factor by which its Cramer-Rao bound grows when the
        group is removed, every parameter estimated jointly,

            D_ig = b_i(I - I_g) / b_i(I) = sqrt( J_i(I) / J_i(I - I_g) ),     J_i(I) = 1/[I^-1]_ii (effective information)

        D_ig >= 1; inf where theta_i is determined by I but not without g; nan where I does not determine it. A group can be
        essential (large D) while carrying little information about theta_i itself (small share and weight), by determining
        parameters correlated with theta_i. Array (n_parameters, n_groups); theta and tolerance as in cramer_rao_bounds.
    """
    groups = [np.asarray(f, dtype=float) for f in group_fisher_information]
    total = sum(groups)
    full = cramer_rao_bounds(total, theta, tolerance=tolerance)
    dependences = np.empty((len(full), len(groups)))
    for g, f in enumerate(groups):
        without = cramer_rao_bounds(total - f, theta, tolerance=tolerance)
        with np.errstate(divide='ignore', invalid='ignore'):
            dependences[:, g] = np.where(np.isfinite(without), without / full, np.inf)
    dependences[~np.isfinite(full)] = np.nan
    return dependences


class GSTCircuitPlanner:
    def __init__(self, gate_names: list[str], qubit_labels: list[int], prep_fiducials: list[list[str]] | None=None,
                    measure_fiducials: list[list[str]] | None=None, germs: list[list[str]] | None=None, germ_powers: list[int] | dict=[1,2,4,8,16],
                    gate_set_model: GateSetModel | None=None, long_sequence_GST: bool=True, evaluator_tolerance: float | None=None,
                    gate_models=None):
        """ Constructor for GST Circuit Planner class. The user passes in the gate names and qubit labels at a minimum.

            - All gates are specified by string label with their qubit argument(s), e.g. 'Gxpi2:0', 'MS:0:1'.
              The global idle gate may be written 'idle' or '[]'.
            - gate_names: the gate set, e.g. ['Gxpi2:0', 'Gypi2:0', 'idle'].
            - prep_fiducials / measure_fiducials / germs: lists of gate-label sequences, e.g. [[], ['Gxpi2:0'], ['Gxpi2:0', 'Gxpi2:0']].
              Defaults are used for any that are not supplied.
            - germ_powers: the powers of each germ in the long-sequence circuits, either
                * a list of positive integers, applied to every germ, e.g. [1, 2, 4, 8, 16], or
                * a dictionary of powers per germ, keyed by germ: a gate label for a single-gate germ, or a tuple of gate labels
                  for a multi-gate germ, e.g. {'idle': list(range(1, 65)), 'Gxpi2:0': [1, 2, 4, 8, 16],
                  ('Gxpi2:1', 'MS:0:1', 'Gxpi2:0'): [1, 2, 4]}. If germs is not given, the dictionary's keys are the germs;
                  otherwise the keys must be exactly the germs.
            - Sets up list of prep gates, measure gates, and germ gates. The class organizes GST circuits based on those gates requested germ powers.
            - Can write the GST circuit sequences to a file.
            - gate_set_model: optional GateSetModel (the models of the prep, POVM, and gates and their parameters, including
              shared parameters), required for sensitivity and Fisher information analysis. The same object can be given to
              the GST solvers (gate_set_tomography.py) so the analysis uses identical parameters.
            - evaluator_tolerance: relative accuracy of the model functions, used to size finite-difference steps (default:
              machine precision, appropriate for matrix exponentials; use the ODE solver tolerance for solver-based models).
            - long GST: 'True' will use germs to do long-gst circuits, 'false' will use only linear gst circuits

        """
        self.qubit_labels = list(qubit_labels)

        # Build GstGate objects from gate names and store them in a dictionary keyed by canonical label
        self._construct_gate_name_to_object_mapping(gate_names)

        # Set up prep/measure/germ circuits depending on user input. A default is used if none is supplied.
        if prep_fiducials is None and measure_fiducials is None:
            if len(self.qubit_labels) == 1:
                # Use standard 1Q GST fiducial choices
                prep_fiducials, measure_fiducials = self.standard_1Q_fiducials(self.qubit_labels[0])
            else:
                prep_fiducials, measure_fiducials = self.standard_nQ_fiducials()
        elif prep_fiducials is None or measure_fiducials is None:
            raise ValueError("Specify both prep_fiducials and measure_fiducials, or neither (to use the defaults).")

        if germs is None and isinstance(germ_powers, dict):
            # The germs are the keys of the per-germ powers
            germs = [self._germ_key_labels(key) for key in germ_powers]
        if germs is None:
            if len(self.qubit_labels) == 1:
                germs = self.standard_1Q_germs(self.gate_names, self.qubit_labels[0])
            elif long_sequence_GST:
                raise ValueError("Default germs are only available for 1-qubit GST. Please specify germs as lists of gate labels, e.g. [['Gxpi2:0'], ['MS:0:1']].")
            else:
                germs = []

        # Set mode --> either standard (gate model agnostic) or gate-model optimized
        self.mode = 'standard'

        # Models and parameters (optional, used for sensitivity / Fisher information analysis)
        if gate_models is not None:
            raise TypeError("gate_models was replaced by gate_set_model = GateSetModel(prep_state_model, POVM_effect_models, gate_models), "
                            "which includes the SPAM models and shared-parameter specification.")
        if gate_set_model is not None and not isinstance(gate_set_model, GateSetModel):
            raise TypeError(f"gate_set_model must be a GateSetModel object; received {type(gate_set_model).__name__}.")
        self.gate_set_model = gate_set_model
        self.evaluator_tolerance = evaluator_tolerance
        # Gate process matrices are cached across every circuit of the design
        self.gate_cache = GateProcessMatrixCache()

        self.long_GST = long_sequence_GST

        # Convert string-based fiducials/germs to internal GstGate sequences
        self.prep_fiducials = [self.to_gst_sequence(fid, 'prep fiducial') for fid in prep_fiducials]
        self.measure_fiducials = [self.to_gst_sequence(fid, 'measure fiducial') for fid in measure_fiducials]
        self.germs = [self.to_gst_sequence(germ, 'germ') for germ in germs]
        # Powers of each germ: self.germ_powers as given (a list for every germ, or a dictionary per germ with canonical keys),
        # and self.germ_powers_by_germ, the list of powers of each germ in self.germs
        self.germ_powers, self.germ_powers_by_germ = self._organize_germ_powers(germ_powers)

        if self.mode == 'optimized':
            raise NotImplementedError("Optimized germ selection is not currently available.")


    @staticmethod
    def _germ_key_labels(key) -> list[str]:
        """ Gate labels of a germ given as a germ_powers dictionary key: a gate label or a tuple of gate labels """
        if isinstance(key, str):
            return [key]
        if isinstance(key, tuple) and len(key) > 0 and all(isinstance(label, str) for label in key):
            return list(key)
        raise TypeError(f"germ_powers keys must be a gate label (single-gate germ) or a tuple of gate labels (multi-gate germ), "
                        f"e.g. 'Gxpi2:0' or ('Gxpi2:1', 'MS:0:1'); received {key!r}.")

    @staticmethod
    def _germ_key(germ: list[GstGate]):
        """ Canonical germ_powers dictionary key of a germ: its gate label, or a tuple of labels for a multi-gate germ """
        labels = tuple(gate.label for gate in germ)
        return labels[0] if len(labels) == 1 else labels

    @staticmethod
    def _validate_powers(powers, context: str) -> list[int]:
        """ A list of distinct positive integer germ powers """
        if isinstance(powers, (str, bytes)) or not hasattr(powers, '__iter__'):
            raise TypeError(f"Germ powers for {context} must be a list of positive integers; received {powers!r}.")
        powers = list(powers)
        if len(powers) == 0:
            raise ValueError(f"Germ powers for {context} are empty.")
        for power in powers:
            if isinstance(power, bool) or not isinstance(power, (int, np.integer)) or power < 1:
                raise ValueError(f"Germ powers must be positive integers; received {power!r} for {context}.")
        if len(set(powers)) != len(powers):
            raise ValueError(f"Repeated germ power in {powers} for {context}.")
        return [int(power) for power in powers]

    def _organize_germ_powers(self, germ_powers) -> tuple:
        """ Validate germ_powers (a list for every germ, or a dictionary per germ) and match them to self.germs """
        if not isinstance(germ_powers, dict):
            powers = self._validate_powers(germ_powers, 'every germ')
            return powers, [list(powers) for _ in self.germs]

        powers_by_key = {}
        for key, powers in germ_powers.items():
            germ = tuple(self.to_gst_sequence(self._germ_key_labels(key), 'germ'))
            if germ in powers_by_key:
                raise ValueError(f"Germ {key!r} appears more than once in germ_powers.")
            powers_by_key[germ] = self._validate_powers(powers, f"germ {key!r}")
        germ_keys = [tuple(germ) for germ in self.germs]
        missing = [self._germ_key(germ) for germ in self.germs if tuple(germ) not in powers_by_key]
        unknown = [self._germ_key(list(germ)) for germ in powers_by_key if germ not in germ_keys]
        if missing or unknown:
            raise ValueError(f"germ_powers must have one entry per germ. Germs without powers: {missing}; powers for germs not in "
                             f"germs: {unknown}. Germs: {[self._germ_key(germ) for germ in self.germs]}.")
        by_germ = [list(powers_by_key[germ]) for germ in germ_keys]
        return {self._germ_key(germ): powers for germ, powers in zip(self.germs, by_germ)}, by_germ

    def _construct_gate_name_to_object_mapping(self, gate_names: list[str]):
        """ Set up the canonical gate label -> GstGate look up dictionary """
        if isinstance(gate_names, str):
            raise TypeError(f"gate_names must be a list of gate labels, e.g. ['Gxpi2:0', 'Gypi2:0']; received the string {gate_names!r}.")
        self.gate_lookup = {}
        for name in gate_names:
            gate = gst_gate_from_label(name)
            if gate.label in self.gate_lookup:
                raise ValueError(f"Gate {name!r} appears more than once in gate_names.")
            for q in gate.qubits:
                if q not in self.qubit_labels:
                    raise ValueError(f"Gate {name!r} acts on qubit {q}, which is not in qubit_labels {self.qubit_labels}.")
            self.gate_lookup[gate.label] = gate
        # Store canonical labels (e.g. '[]' -> 'idle')
        self.gate_names = list(self.gate_lookup.keys())

    def generate_gst_circuits(self) -> list:
        """ Generate the GST circuits: the linear-GST circuits, then (for long-sequence GST) the germ circuits.

            Circuits that apply the same gate sequence are the same experiment, however they are structured (e.g. fiducial
            X(pi/2) then gate X(pi/2), or germ X(pi/2) with power 2), so only the first occurrence of each gate sequence is
            kept. The linear-GST circuits come first, so they are kept with their linear-GST structure, and every gate sequence
            linear GST needs remains (linear GST looks up circuits by gate sequence).
        """

        gst_circuits = []
        unique = set()

        if self.long_GST:
            circuits = self._linear_gst_circuits() + self._long_gst_circuits()
        else:
            circuits = self._linear_gst_circuits()

        for circ in circuits:
            key = tuple(circ.expanded_gates)

            if key not in unique:
                unique.add(key)
                gst_circuits.append(circ)

        self.gst_circuits = gst_circuits
        return gst_circuits

    def _linear_gst_circuits(self) -> list:
        """ Linear GST circuits (no germ powers). Consists of two circuit sets:

            1. Fiducial prep & measure 
            2. Fidcuial prep, gate, then measure. 

        """ 
        circuits = []

        # Group 1: Fiducial prep & measure 
        for prep_fiducial in self.prep_fiducials:
            for measure_fiducial in self.measure_fiducials:
                circuits.append( GstCircuit._from_gst_gates(prep_fiducial, [], 1, measure_fiducial, self.qubit_labels)) 

        # Group 2: Fiducial prep, gate, and measure. For each gate, run the prep & measure circuits. 
        for gate in self.gate_lookup.values():
            for prep_fiducial in self.prep_fiducials:
                for measure_fiducial in self.measure_fiducials:
                    circuits.append( GstCircuit._from_gst_gates(prep_fiducial, [gate], 1, measure_fiducial, self.qubit_labels)) 

        do_nothing_circuit = GstCircuit._from_gst_gates([], [], 1, [], self.qubit_labels)
        if do_nothing_circuit not in circuits:
            circuits.insert(0, do_nothing_circuit)

        return circuits 

    def _long_gst_circuits(self) -> list:
        """ Long-form GST circuits: fiducial_prep + prep^{germ} + fiducial_measure """ 
        assert self.long_GST
        circuits = []
        for germ, powers in zip(self.germs, self.germ_powers_by_germ):
            for power in powers:
                for prep_fiducial in self.prep_fiducials:
                    for measure_fiducial in self.measure_fiducials:
                        circuits.append( GstCircuit._from_gst_gates(prep_fiducial, germ, power, measure_fiducial, self.qubit_labels)) 

        return circuits 

    def write_circuit_plan(self, filepath: str | Path, N_qubits: int = 1):
        """ Writes a gst data file compatible with the parser """ 
        self.generate_gst_circuits()

        d = 2**N_qubits # Hilbert space dimensionality 
        outcome_labels = [''.join(bits) for bits in product('01', repeat=N_qubits)] 

        with open(filepath, 'w') as f:
            # Write the header 
            columns = ", ".join(f"{outcome} count" for outcome in outcome_labels)
            f.write(f"## Columns = {columns}\n")

            for circ in self.gst_circuits:
                f.write(f"{circ.build_circuit_string()}\n")
                       
    @staticmethod
    def standard_1Q_fiducials(qubit: int=0) -> tuple[list[list[str]], list[list[str]]]:
        """ For 1Q gates, the fiducial circuits are the standard choices for {X_pi/2, Y_pi/2} gates.

            - returns the prep and measure fiducials as lists of gate-label sequences

        """
        X_pi2 = f'Gxpi2:{qubit}'
        Y_pi2 = f'Gypi2:{qubit}'

        # include empty list for "do nothing for no time" initial sequence
        # We should only need 4 fiducials for informational completeness
        fiducials = [[], [X_pi2], [Y_pi2], [X_pi2, X_pi2]]
        return fiducials, [list(fid) for fid in fiducials]

    def standard_nQ_fiducials(self) -> tuple[list[list[str]], list[list[str]]]:
        """N-qubit fiducial from tensor product of 1Q fiducial sets """
        from itertools import product as iter_product
        single_qubit_fids = {}
        for q in self.qubit_labels:
            gx = f'Gxpi2:{q}'
            gy = f'Gypi2:{q}'
            single_qubit_fids[q] = [
                [],
                [gx],
                [gy],
                [gx, gx],
            ]

        fiducials = []
        # Cartesian product across all qubits for N qubits
        for combo in iter_product(*(single_qubit_fids[q] for q in self.qubit_labels)):
            # Make gate lists from each qubit
            fid = []
            for gate_list in combo:
                fid.extend(gate_list)
            fiducials.append(fid)

        return fiducials, [list(fid) for fid in fiducials]


    @staticmethod
    def standard_1Q_germs(gate_names: list[str], qubit: int=0) -> list[list[str]]:
        """ For 1Q gates, the germs are the gates themselves and specific combinations of them.

            - returns the list of germs; each germ is a list of gate labels

        """
        X_pi2 = f'Gxpi2:{qubit}'
        Y_pi2 = f'Gypi2:{qubit}'

        has_idle = any(gst_gate_from_label(name).is_idle for name in gate_names)
        if has_idle:
            germs = [ [X_pi2], [Y_pi2], ['idle'], [X_pi2, Y_pi2], [X_pi2, X_pi2, Y_pi2] ]
        else:
            germs = [ [X_pi2], [Y_pi2], [X_pi2, Y_pi2], [X_pi2, X_pi2, Y_pi2] ]

        return germs

    def _generate_candidate_germs_1Q(self, gate_names: list[str]) -> list:
        """Generate a comprehensive set of candidate germs for 1Q optimization."""
        X_pi2 = 'Gxpi2:0'
        Y_pi2 = 'Gypi2:0'
        idle = 'idle'
        gate_names = [gst_gate_from_label(name).label for name in gate_names]

        # Generate comprehensive candidate set
        candidates = []

        # Single gates
        if X_pi2 in gate_names:
            candidates.append([X_pi2])
        if Y_pi2 in gate_names:
            candidates.append([Y_pi2])
        if 'idle' in gate_names:
            candidates.append([idle])

        # Two-gate sequences
        if X_pi2 in gate_names and Y_pi2 in gate_names:
            candidates.extend([
                [X_pi2, Y_pi2],
                [Y_pi2, X_pi2],
                [X_pi2, X_pi2],
                [Y_pi2, Y_pi2]
            ])

        # Three-gate sequences
        if X_pi2 in gate_names and Y_pi2 in gate_names:
            candidates.extend([
                [X_pi2, X_pi2, Y_pi2],
                [Y_pi2, Y_pi2, X_pi2],
                [X_pi2, Y_pi2, X_pi2],
                [Y_pi2, X_pi2, Y_pi2],
                [X_pi2, X_pi2, X_pi2],
                [Y_pi2, Y_pi2, Y_pi2]
            ])

        # Four-gate sequences (for more comprehensive coverage)
        if X_pi2 in gate_names and Y_pi2 in gate_names:
            candidates.extend([
                [X_pi2, Y_pi2, X_pi2, Y_pi2],
                [X_pi2, X_pi2, Y_pi2, Y_pi2],
                [X_pi2, Y_pi2, Y_pi2, X_pi2]
            ])

        return candidates


    @staticmethod
    def write_all_circuit_outcomes(filename: str, circuits: list[GstCircuit]): 
        """ Writes all circuit information to a file """
        N_qubits = circuits[0].num_qubits 
        d = 2**N_qubits # Hilbert space dimensionality 
        outcome_labels = [''.join(bits) for bits in product('01', repeat=N_qubits)] 

        with open(filename, 'w') as f:
            # Write the header 
            columns = ", ".join(f"{outcome} count" for outcome in outcome_labels)
            f.write(f"## Columns = {columns}\n")

            for circ in circuits:
                f.write(circ._format_circuit_line() + "\n")

    def create_circuit_outcomes_file(self, filename: str): 
        """ Creates a GST circuit file with appropriate header """ 
        N_qubits = len(self.qubit_labels)
        d = 2**N_qubits # Hilbert space dimensionality 
        outcome_labels = [''.join(bits) for bits in product('01', repeat=N_qubits)] 

        with open(filename, 'w') as f:
            # Write the header 
            columns = ", ".join(f"{outcome} count" for outcome in outcome_labels)
            f.write(f"## Columns = {columns}\n")

    def to_gst_gate(self, label: str) -> GstGate:
        """ Converts a gate label (string) to a GstGate, checking it belongs to the planner's gate set.

            The idle gate ('idle' or '[]') is always permitted.
        """
        gate = gst_gate_from_label(label)
        if gate.is_idle or gate.label in self.gate_lookup:
            return self.gate_lookup.get(gate.label, gate)
        raise ValueError(f"Gate {label!r} is not in the planner's default gate set {self.gate_names}.")

    def to_gst_sequence(self, seq: list[str], role: str='gate sequence') -> list[GstGate]:
        """ Converts a list of gate labels (e.g. ['Gxpi2:0', 'Gypi2:0']) to a list of GstGates. """
        if isinstance(seq, str):
            raise TypeError(f"Each {role} must be a list of gate labels, e.g. ['Gxpi2:0', 'Gypi2:0']; received the string {seq!r}. "
                            f"Wrap single gates in a list, e.g. [{seq!r}].")
        return [self.to_gst_gate(g) for g in seq]


    ### Circuit sensitivity and Fisher information (requires model parameters) ###
    def _require_gate_set_model(self) -> GateSetModel:
        if self.gate_set_model is None:
            raise ValueError("Sensitivity and Fisher information analysis requires the gate-set models: construct the planner with "
                             "gate_set_model = GateSetModel(prep_state_model, POVM_effect_models, gate_models), or set planner.gate_set_model.")
        return self.gate_set_model

    def _compute_germ_process_matrix(self, germ, theta):
        """Compute the process matrix for a germ at the parameter vector theta (see self.gate_set_model.parameter_names).

        Args:
            germ: List of GstGate objects representing the germ
            theta: parameter vector, or a dictionary of parameter names to values

        Returns:
            Process matrix for the germ sequence
        """
        gate_set_model = self._require_gate_set_model()
        theta = gate_set_model.parse_theta(theta)
        d2 = gate_set_model.prep_state(theta).size
        germ_process_matrix = np.eye(d2, dtype=complex)
        for gate in germ:
            germ_process_matrix = gate_set_model.gate_process_matrix(gate, theta) @ germ_process_matrix
        return germ_process_matrix

    def build_circuit_process_matrix_function(self, circuit: GstCircuit) -> Circuit_Process_Matrix_Function | None:
        """ Circuit process matrix function (Circuit_Process_Matrix_Function) whose keyword arguments are the global
            parameter names of self.gate_set_model, e.g. 'shared:amplitude_noise_strength' or 'MS:0:1.phi_error', so shared
            parameters are a single argument. Gate process matrices are cached across all circuits of the planner.
            Returns None for an empty circuit.
        """
        gate_set_model = self._require_gate_set_model()
        gates = list(circuit.expanded_gates)
        if not gates:
            return None
        missing = sorted({gate.label for gate in gates if gate not in gate_set_model.gate_models})
        if missing:
            raise ValueError(f"No gate models for {missing} in the planner's gate set model (models exist for {[g.label for g in gate_set_model.gate_models]}).")

        # Map each gate argument, namespaced by gate label, to its global parameter name (shared arguments map to one name)
        parameter_names = {}
        for gate in dict.fromkeys(gates):
            argument_names = inspect.signature(gate_set_model.evaluation_gate_models[gate]).parameters.keys()
            for argument, global_name in zip(argument_names, gate_set_model.argument_names(gate)):
                parameter_names[f"{gate.label}.{argument}"] = global_name

        # Circuit-level noise (GateSetModel.set_circuit_noise): averaged by the helper over the same realizations as the GST
        # likelihood, displacing only the gate set model's noisy gates; its distribution parameters take their global names
        noise, noisy_labels = None, None
        noisy_gates = [g for g in dict.fromkeys(gates) if g in gate_set_model.circuit_noise_gates]
        if noisy_gates:
            noise = gate_set_model.circuit_noise
            noisy_labels = [g.label for g in noisy_gates]
            for argument, global_name in zip(gate_set_model.model_parameter_names[CIRCUIT_NOISE],
                                             gate_set_model.argument_names(CIRCUIT_NOISE)):
                parameter_names[argument] = global_name

        # The helper composes its gate sequence left to right as matrices, i.e. last-applied gate first
        evaluation_models = gate_set_model.evaluation_gate_models   # interpolated where requested
        return Circuit_Process_Matrix_Function([evaluation_models[g] for g in gates[::-1]], separator='.',
                    gate_labels=[g.label for g in gates[::-1]], parameter_names=parameter_names,
                    gate_cache=self.gate_cache, evaluator_tolerance=self.evaluator_tolerance,
                    noise=noise, noisy_gate_labels=noisy_labels)

    def _circuit_probability_derivatives(self, circuit: GstCircuit, parameter_values, order: int):
        """ Outcome probabilities of a circuit (prep and POVM models included) and their derivatives with respect to every
            parameter the circuit depends on.

            Returns (outcome labels, parameter indices, probabilities, jacobian [param, outcome], hessian [param, param, outcome] or None)
        """
        gate_set_model = self._require_gate_set_model()
        theta_0 = gate_set_model.parse_theta(parameter_values)
        names = gate_set_model.parameter_names
        circuit_function = self.build_circuit_process_matrix_function(circuit)

        # Parameters the probabilities depend on: prep, POVM, the circuit's gates, and the circuit noise if it acts on them
        models = ['prep', 'POVM'] + list(dict.fromkeys(circuit.expanded_gates))
        if set(gate_set_model.circuit_noise_gates).intersection(circuit.expanded_gates):
            models.append(CIRCUIT_NOISE)
        wrt = gate_set_model.parameter_indices_of_models(models)
        outcome_labels = list(gate_set_model.measurement_effects(theta_0).keys())
        circuit_arguments = [] if circuit_function is None else [(name, names.index(name)) for name in circuit_function.parameter_names]

        def probabilities(x):
            theta = theta_0.copy()
            theta[wrt] = x
            rho = gate_set_model.prep_state(theta)
            effects = gate_set_model.measurement_effects(theta)
            effect_matrix = np.vstack([np.asarray(effects[label]) for label in outcome_labels])
            if circuit_function is not None:
                rho = circuit_function(**{name: theta[i] for name, i in circuit_arguments}) @ rho
            return np.real(effect_matrix @ rho)

        bounds = [gate_set_model.layout['bounds'][i] for i in wrt]
        probs, jacobian, hessian = finite_difference_derivatives(probabilities, theta_0[wrt], order=order,
                                        evaluator_tolerance=self.evaluator_tolerance, bounds=bounds)
        return outcome_labels, wrt, probs, jacobian, hessian

    def compute_circuit_sensitivity(self, circuit: GstCircuit, parameter_values: Vector | dict | None=None) -> dict:
        """ Derivatives of a circuit's outcome probabilities with respect to the gate-set parameters it depends on
            (prep, POVM, and the circuit's gates).

            - parameter_values: point of evaluation, as a parameter vector (order of self.gate_set_model.parameter_names) or a
                dictionary of parameter names to values; unlisted parameters use their specified initial guesses.

            Returns {parameter name: {outcome label: dp_outcome/dparameter}}
        """
        names = self._require_gate_set_model().parameter_names
        outcome_labels, wrt, _, jacobian, _ = self._circuit_probability_derivatives(circuit, parameter_values, order=1)
        return {names[i]: dict(zip(outcome_labels, jacobian[a])) for a, i in enumerate(wrt)}

    def compute_circuit_sensitivities(self, gst_circuits: list[GstCircuit], parameter_values: Vector | dict | None=None) -> dict:
        """ compute_circuit_sensitivity() for each circuit, keyed by the circuit's expanded gate sequence """
        return {tuple(circ.expanded_gates): self.compute_circuit_sensitivity(circ, parameter_values) for circ in gst_circuits}

    def _circuit_shots(self, circuit: GstCircuit, N_shots: int | None) -> int:
        if N_shots is not None:
            return N_shots
        if circuit.measurement_data is None:
            raise ValueError(f"Circuit {circuit.build_circuit_string()} has no measurement data; pass N_shots for planned circuits.")
        return circuit.measurement_data.total_counts

    def compute_circuit_fisher_information(self, circuit: GstCircuit, parameter_values: Vector | dict | None=None, N_shots: int | None=None,
                                            include_hessian: bool=False) -> tuple[dict, Matrix]:
        """ Fisher information of a circuit's outcomes about the gate-set parameters, including the prep and POVM models.

            I_ij = N sum_k (dp_k/dtheta_i)(dp_k/dtheta_j) / p_k   [ - N sum_k d2p_k/dtheta_i dtheta_j, if include_hessian ]

            The Hessian term sums to zero for a complete POVM (sum_k p_k = 1), so it is excluded by default.

            - parameter_values: point of evaluation (vector or dictionary; unlisted parameters use their initial guesses).
            - N_shots: number of shots; defaults to the circuit's measurement data counts.

            Returns (dictionary {(name_i, name_j): I_ij} over the parameters the circuit depends on, full matrix in the order of
            self.gate_set_model.parameter_names)
        """
        gate_set_model = self._require_gate_set_model()
        names = gate_set_model.parameter_names
        N = self._circuit_shots(circuit, N_shots)
        _, wrt, probs, jacobian, hessian = self._circuit_probability_derivatives(circuit, parameter_values, order=2 if include_hessian else 1)
        p = np.clip(probs, NUMERICAL_EQUIVALENCE_THRESHOLD, 1. - NUMERICAL_EQUIVALENCE_THRESHOLD)

        block = N * np.einsum('ik,jk->ij', jacobian / p, jacobian)
        if include_hessian:
            block -= N * hessian.sum(axis=-1)

        FI_matrix = np.zeros((len(names), len(names)))
        FI_matrix[np.ix_(wrt, wrt)] = block
        FI_dict = {(names[i], names[j]): block[a, b] for a, i in enumerate(wrt) for b, j in enumerate(wrt)}
        return FI_dict, FI_matrix

    def compute_design_fisher_information(self, gst_circuits: list[GstCircuit], parameter_values: Vector | dict | None=None,
                                            N_shots: int | None=None, include_hessian: bool=False) -> tuple[dict, dict]:
        """ compute_circuit_fisher_information() for each circuit (including the empty circuit, which is informative about SPAM),
            keyed by the circuit's expanded gate sequence.

            Returns (Fisher information dictionaries, Fisher information matrices)
        """
        fisher_information = {}
        fisher_information_matrices = {}
        for circ in gst_circuits:
            key = tuple(circ.expanded_gates)
            fisher_information[key], fisher_information_matrices[key] = self.compute_circuit_fisher_information(
                circ, parameter_values, N_shots=N_shots, include_hessian=include_hessian)
        return fisher_information, fisher_information_matrices

    def compute_design_eigenvalues_and_inverse_fisher_matrix(self, fisher_information_matrices: dict) -> tuple[dict, dict]:
        """ Compute eigenvalues of the Fisher information matrix accumulated over the design, circuit by circuit, and its inverse
            (the Cramer-Rao bound on the covariance of the parameter estimates). The inverse is None while the accumulated
            matrix is singular (not yet every parameter is informed by the circuits so far). """
        eigenvalues = {}
        inverse_Fisher_infos = {}
        I_accumulated = None
        singular = 0
        for circ, fisher_info in fisher_information_matrices.items():
            I_accumulated = fisher_info.copy() if I_accumulated is None else I_accumulated + fisher_info
            eigenvalues[circ] = np.linalg.eigvalsh(I_accumulated)
            if eigenvalues[circ][0] <= 1e-12 * max(eigenvalues[circ][-1], 1e-300):
                inverse_Fisher_infos[circ] = None
                singular += 1
            else:
                inverse_Fisher_infos[circ] = np.linalg.inv(I_accumulated)
        if singular == len(fisher_information_matrices) and singular > 0:
            warnings.warn("The accumulated Fisher information matrix is singular for the whole design: some parameters are not "
                          "determined by these circuits.")
        return eigenvalues, inverse_Fisher_infos

    def compute_fisher_information_matrices(self, gst_circuits: list[GstCircuit], parameter_values: Vector | dict | None=None,
                                            N_shots: int | None=None) -> np.ndarray:
        """ Fisher information matrix of each circuit, as an array (n_circuits, n_parameters, n_parameters) in the order of
            gst_circuits and of self.gate_set_model.parameter_names (repeated circuits keep their own entries).

                I_ij = N sum_k (dp_k/dtheta_i)(dp_k/dtheta_j) / p_k

            The same quantity as compute_circuit_fisher_information, computed for all the circuits together from the outcome
            probabilities of the GST likelihood (gate_set_tomography.predict_circuit_probabilities: exact gate models, with the
            circuit-noise average if any, and runs of a repeated gate composed as matrix powers), differentiated by finite
            differences in every parameter (finite_difference_derivatives: steps sized by the planner's evaluator_tolerance,
            one-sided at the parameter bounds). Each finite-difference step evaluates every circuit once, so the cost grows with
            the number of parameters rather than the number of gates in the circuits; for many or long circuits this is much
            faster than compute_design_fisher_information.

            - parameter_values: point of evaluation (vector or dictionary; unlisted parameters use their initial guesses).
            - N_shots: shots per circuit; defaults to each circuit's measurement data counts.
        """
        # Imported here: the planner is a design tool and only needs the GST module for its probabilities
        from ionsim.gate_set_tomography import predict_circuit_probabilities
        gate_set_model = self._require_gate_set_model()
        theta = gate_set_model.parse_theta(parameter_values)
        shots = np.array([self._circuit_shots(circ, N_shots) for circ in gst_circuits], dtype=float)
        outcome_labels = list(gate_set_model.measurement_effects(theta).keys())

        def probabilities(x):                                                    # (n_circuits, n_outcomes)
            predicted = predict_circuit_probabilities(gst_circuits, gate_set_model, x)
            return np.array([[p[label] for label in outcome_labels] for p in predicted])

        p0, jacobian, _ = finite_difference_derivatives(probabilities, theta, order=1,
                                                        evaluator_tolerance=self.evaluator_tolerance,
                                                        bounds=gate_set_model.layout['bounds'])
        # jacobian: (n_parameters, n_circuits, n_outcomes)
        return shots[:, None, None] * np.einsum('ick,jck,ck->cij', jacobian, jacobian, 1. / p0)

    def compute_cramer_rao_bounds(self, fisher_information: Matrix, parameter_values: Vector | dict | None=None,
                                  relative: bool=False) -> np.ndarray:
        """ Cramer-Rao bounds on the standard deviations of the parameter estimates, sqrt(diag(I^-1)), from a (total) Fisher
            information matrix, in the order of self.gate_set_model.parameter_names; with relative=True, divided by |parameter|.

            Parameters that the information does not determine (alone or in combination with others) get nan, while the
            determined parameters still get their bounds, so a design can be evaluated before it informs every parameter. The
            inverse is taken in units of each parameter's magnitude (I_ij |theta_i| |theta_j|), which makes the determinacy test
            independent of the parameters' units (a raw Fisher matrix with parameters of ~1e-3 and ~1e3 is badly conditioned).

            - parameter_values: the parameter values the information refers to (vector or dictionary; unlisted parameters use
                their initial guesses), used for the scaling and for relative bounds.
        """
        theta = self._require_gate_set_model().parse_theta(parameter_values)
        return cramer_rao_bounds(fisher_information, theta, relative)

    def compute_accumulated_cramer_rao_bounds(self, fisher_information_matrices: np.ndarray,
                                              parameter_values: Vector | dict | None=None, relative: bool=False) -> np.ndarray:
        """ compute_cramer_rao_bounds() of the Fisher information accumulated over the circuits, circuit by circuit: an array
            (n_circuits, n_parameters) whose row k is the bound after the first k + 1 circuits (e.g. to compare designs or the
            stages of a design by the number of circuits). fisher_information_matrices: (n_circuits, n_parameters, n_parameters),
            e.g. from compute_fisher_information_matrices. """
        theta = self._require_gate_set_model().parse_theta(parameter_values)
        accumulated = np.cumsum(np.asarray(fisher_information_matrices, dtype=float), axis=0)
        return np.array([cramer_rao_bounds(fisher, theta, relative) for fisher in accumulated])

    def compute_information_attribution(self, fisher_information_matrices: np.ndarray | dict, groups: list,
                                        parameter_values: Vector | dict | None=None) -> dict:
        """ Which groups of circuits (e.g. experiment types) determine which parameters: per parameter and group, the diagonal
            information share, the information weight (fraction of the estimate's variance from the group, correlations
            included) and the dependence (factor by which the parameter's Cramer-Rao bound grows without the group). See
            information_shares, information_weights and information_dependences. All three are local (at parameter_values)
            and independent of a common number of shots per circuit.

            - fisher_information_matrices: per-circuit Fisher information, an array (n_circuits, n_parameters, n_parameters)
                (compute_fisher_information_matrices) or a dictionary of matrices (compute_design_fisher_information).
            - groups: a group label for each circuit, in the same order.
            - parameter_values: as in compute_cramer_rao_bounds (scaling of the determinacy test).

            Returns {'groups': labels in order of first appearance, 'parameter_names': ..., 'share', 'weight', 'dependence':
            arrays (n_parameters, n_groups)}
        """
        gate_set_model = self._require_gate_set_model()
        theta = gate_set_model.parse_theta(parameter_values)
        if isinstance(fisher_information_matrices, dict):
            fisher_information_matrices = list(fisher_information_matrices.values())
        matrices = np.asarray(fisher_information_matrices, dtype=float)
        groups = list(groups)
        if len(groups) != len(matrices):
            raise ValueError(f"{len(groups)} group labels for {len(matrices)} circuits")
        labels = list(dict.fromkeys(groups))
        group_information = [matrices[[k for k, g in enumerate(groups) if g == label]].sum(axis=0) for label in labels]
        return {'groups': labels, 'parameter_names': list(gate_set_model.parameter_names),
                'share': information_shares(group_information),
                'weight': information_weights(group_information, theta),
                'dependence': information_dependences(group_information, theta)}

    def write_circuit_design(self, filepath):
        """ Writes a design yaml file with circuit design information """
        #filename = 'GST_circuit_design.yaml'  

        def gate_list_to_dict(gate_list):
            """ Convert list of Gate objects to a dictionary format """ 
            return [{'name' : g.name, 'qubits' : list(g.qubits)} for g in gate_list]


        def fiducials_to_dict(fiducials):            
            """ Convert list of fiducial sequences (list of GstGates) to dictionary."""
            return [gate_list_to_dict(fid) for fid in fiducials]


        design = {
            'gate_names' : self.gate_names,
            'qubit_labels' : self.qubit_labels,
            'prep_fiducials' : fiducials_to_dict(self.prep_fiducials), 
            'measure_fiducials' : fiducials_to_dict(self.measure_fiducials),
            'germs': fiducials_to_dict(self.germs),
            # one list of powers for every germ, or a list of powers per germ (parallel to 'germs')
            'germ_powers' : self.germ_powers if isinstance(self.germ_powers, list) else self.germ_powers_by_germ,
            'long_sequence_GST' : self.long_GST,
        }

        with open(filepath, 'w') as f:
            yaml.dump(design, f, default_flow_style=False, sort_keys=False) 

    @classmethod
    def load_design(cls, filepath):
        """ Load an experimental design from a YAML file, returns the planner class instance """ 

        def dict_to_gate_list(dict_list):
            """ Converts dictionary list of gates to a list of gate labels (strings) """
            return [GstGate(name=g['name'], qubits = tuple(g['qubits'] or ())).label
                for g in dict_list]
        

        def dict_to_fiducials(fid_list):
            """ Converts dictionary list of fiducials to lists of gate labels """
            return [dict_to_gate_list(fid) for fid in fid_list]
            

        with open(filepath, 'r') as f:
            design = yaml.safe_load(f)

        germs = dict_to_fiducials(design['germs'])
        germ_powers = design['germ_powers']
        if isinstance(germ_powers, list) and germ_powers and all(isinstance(powers, list) for powers in germ_powers):
            # powers per germ, parallel to the germs
            if len(germ_powers) != len(germs):
                raise ValueError(f"The design has {len(germs)} germs but {len(germ_powers)} lists of germ powers.")
            germ_powers = {tuple(germ): powers for germ, powers in zip(germs, germ_powers)}

        # Design files written before long_sequence_GST was recorded are read as long-sequence designs (as before)
        planner = cls(gate_names = design['gate_names'], qubit_labels = design['qubit_labels'],
                    prep_fiducials = dict_to_fiducials(design['prep_fiducials']),
                    measure_fiducials = dict_to_fiducials(design['measure_fiducials']),
                    germs = germs, germ_powers = germ_powers, long_sequence_GST = design.get('long_sequence_GST', True))

        return planner 
