import unittest
import numpy as np
import scipy.constants as const
from scipy.linalg import eigh
from ionsim.trapped_ion_mode_analysis import (TrappedIonCrystal, IonChain, BranchType,
                                             compute_interchain_mode_coupling,
                                             compute_interchain_mode_coupling_matrix)
from ionsim.ionsim_error import IonSimError
from ionsim.testing import assert_array_close

TPI = 2*np.pi
class TestModeAnalysis(unittest.TestCase):

    def setUp(self):
        """Set up the necessary objects for testing."""
        # Set up tests with a list of dictionaries: 
        self.test_cases = [
            {
                'test name' : 'single ion 171Yb',
                'mass' : 170.936, # amu  
                'omega x' : 10. * TPI * 1E6,  # rad/s 
                'omega y' : 1.9 * TPI * 1E6,
                'omega z' : 0.5 * TPI * 1E6,
                'N' : 1, # number of ions 
                'wavenumber' : TPI / (355.0*1E-9), # 1/m
                'charge' : 1 
            },
            {
                'test name' : 'two ion 171Yb',
                'mass' : 170.936, # amu  
                'omega x' : 2. * TPI * 1E6,  # rad/s 
                'omega y' : 1.5 * TPI * 1E6,
                'omega z' : 0.5 * TPI * 1E6,
                'N' : 2, # number of ions 
                'wavenumber' : TPI / (355.0*1E-9), # 1/m
                'charge' : 1 
            }
        ]
        self.mode_analyzers = {
            case['test name'] : TrappedIonCrystal(case['N'], case['omega x'], case['omega y'], case['omega z'], case['mass'], case['charge']) 
                for case in self.test_cases
            }

        # Compute Lamb-Dicke parameter analytical reference for each case  
        self.references = {}

        # 1. Single ion case: 
        k = self.test_cases[0]['wavenumber']
        eta_x, eta_y, eta_z = self.mode_analyzers['single ion 171Yb'].compute_reference_single_ion_lamb_dicke_factors(k)
        etas_analytical = np.zeros((3, 1, 3), dtype = np.complex128)
        etas_analytical[0, 0, 2] = eta_x
        etas_analytical[1, 0, 1] = eta_y
        etas_analytical[2, 0, 0] = eta_z
        self.references['single ion 171Yb'] = etas_analytical

        # 2. Two-ion case: 
        k = self.test_cases[1]['wavenumber']
        eta_x, eta_y, eta_z = self.mode_analyzers['two ion 171Yb'].compute_reference_single_ion_lamb_dicke_factors(k)
        wx = self.test_cases[1]['omega x']
        wy = self.test_cases[1]['omega y']
        wz = self.test_cases[1]['omega z']

        wy_tilt = np.sqrt(wy**2 - wz**2)
        wx_tilt = np.sqrt(wx**2 - wz**2)
        eta_COM_x = eta_x / np.sqrt(2)
        eta_COM_y = eta_y / np.sqrt(2)
        eta_COM_z = eta_z / np.sqrt(2)
        eta_stretch_z = eta_z /np.sqrt(2) /3**(1/4)
        # Two-ion tilt (rocking) modes have w_tilt^2 = w_r^2 - w_z^2, so eta_tilt = k sqrt(hbar / (2 m w_tilt)) / sqrt(2)
        eta_tilt_x = eta_x / np.sqrt(2) / np.sqrt(wx_tilt / wx) 
        eta_tilt_y = eta_y / np.sqrt(2) / np.sqrt(wy_tilt / wy) 
        etas_analytical = np.zeros((3, 2, 6), dtype = np.complex128)
        etas_analytical[0, 0, 5] = eta_COM_x
        etas_analytical[0, 1, 5] = eta_COM_x
        etas_analytical[0, 0, 4] = eta_tilt_x
        etas_analytical[0, 1, 4] = -eta_tilt_x
        etas_analytical[1, 0, 3] = eta_COM_y
        etas_analytical[1, 1, 3] = eta_COM_y
        etas_analytical[1, 0, 2] = eta_tilt_y
        etas_analytical[1, 1, 2] = -eta_tilt_y
        etas_analytical[2, 0, 0] = eta_COM_z
        etas_analytical[2, 1, 0] = eta_COM_z
        etas_analytical[2, 0, 1] = eta_stretch_z
        etas_analytical[2, 1, 1] = -eta_stretch_z
        self.references['two ion 171Yb'] = etas_analytical


    def test_mode_analysis_solvers(self):
        # Test functionality of mode analysis for computing Lamb-Dicke parameters as compared to a reference
        # Compute Lamb-Dicke parameters for all test cases
        for case, mode_analyzer, reference_values in zip(self.test_cases, self.mode_analyzers.values(), self.references.values()):
            # Compute and store Lamb-Dicke parameters:
            computed_Lamb_Dicke_parameters = case['wavenumber'] * mode_analyzer.calculate_mode_participation_factors()
            # With the phase convention (largest component real and positive, ties -> lowest index), the
            # parameters are real and the relative signs of the reference (COM +/+, tilt/stretch +/-) hold.
            self.assertTrue(np.isrealobj(computed_Lamb_Dicke_parameters))
            assert_array_close(computed_Lamb_Dicke_parameters, np.real(reference_values), atol = 1E-10, rtol=None)

    def test_linear_ion_chain_analysis(self):
        """Test the IonChain class with a 5-ion Yb+ chain."""
        # Create a 5-ion linear chain of Yb+ ions
        num_ions = 5
        TPI = 2*np.pi
        omega_x = TPI * 9e6  # 10 MHz
        omega_y = TPI * 10e6  # 10 MHz
        omega_z = TPI * 1e6   # 1 MHz (axial frequency typically lower)
        atomic_mass = 170.936  # Yb+ mass in amu
        atomic_charge = 1      

        # Create and analyze the linear chain
        chain = IonChain(num_ions, omega_x, omega_y, omega_z, atomic_mass, atomic_charge)

        # Test that we can get ion spacing
        spacing = chain.get_ion_spacing()
        self.assertEqual(spacing.shape, (num_ions-1,))
        self.assertTrue(np.all(spacing > 0))  # All spacings should be positive

        # Test that we can get center of mass
        com_x, com_y, com_z = chain.get_trap_frame_center_of_mass_position()
        self.assertIsInstance(com_x, (float, np.floating))
        self.assertIsInstance(com_y, (float, np.floating))
        self.assertIsInstance(com_z, (float, np.floating))

        # Test that we can get mode frequencies
        axial_freqs = chain.get_axial_mode_frequencies()
        radial_x_freqs = chain.get_radial_mode_frequencies('radial0')
        radial_y_freqs = chain.get_radial_mode_frequencies('radial1')

        self.assertEqual(axial_freqs.shape, (num_ions,))
        self.assertEqual(radial_x_freqs.shape, (num_ions,))
        self.assertEqual(radial_y_freqs.shape, (num_ions,))

        # Test mode participation factors by branch
        mode_pf_by_branch = chain.get_mode_participation_factors_by_branch()
        self.assertIn('radial0', mode_pf_by_branch)
        self.assertIn('radial1', mode_pf_by_branch)
        self.assertIn('axial', mode_pf_by_branch)

        # Test that frequencies are positive
        self.assertTrue(np.all(axial_freqs > 0))
        self.assertTrue(np.all(radial_x_freqs > 0))
        self.assertTrue(np.all(radial_y_freqs > 0))

        # Test Lamb-Dicke parameter calculations
        wavenumber = 2 * np.pi / (355.0 * 1e-9)  # example laser wavelength used with Yb+

        # Test full Lamb-Dicke parameter matrix
        wavevector = wavenumber * np.array([np.cos(np.pi/4.), np.sin(np.pi/4.), 0.]) # perpendicular to the axial chain 
        full_ld_params = chain.calculate_lamb_dicke_parameters_full(wavevector)
        num_modes = 3*num_ions
        self.assertEqual(full_ld_params.shape, (num_ions, num_modes))

        # Test branch-organized Lamb-Dicke parameters
        ld_by_branch = chain.calculate_lamb_dicke_parameters_by_branch(wavevector)
        self.assertIn('radial0', ld_by_branch)
        self.assertIn('radial1', ld_by_branch)
        self.assertIn('axial', ld_by_branch)
        self.assertEqual(ld_by_branch['radial0'].shape, (num_ions, num_ions))
        self.assertEqual(ld_by_branch['radial1'].shape, (num_ions, num_ions))
        self.assertEqual(ld_by_branch['axial'].shape, (num_ions, num_ions))

        # Test axial Lamb-Dicke parameters
        axial_ld = chain.get_axial_lamb_dicke_parameters(wavevector)
        self.assertEqual(axial_ld.shape, (num_ions, num_ions))

        # Test radial Lamb-Dicke parameters
        radial_x_ld = chain.get_radial_lamb_dicke_parameters(wavevector, 'radial0')
        radial_y_ld = chain.get_radial_lamb_dicke_parameters(wavevector, 'radial1')
        self.assertEqual(radial_x_ld.shape, (num_ions, num_ions))
        self.assertEqual(radial_y_ld.shape, (num_ions, num_ions))

        # Verify that branch-organized LD params match the corresponding parts of full matrix
        n_modes_per_branch = num_ions
        np.testing.assert_array_almost_equal(ld_by_branch['radial0'], full_ld_params[:, :n_modes_per_branch])
        np.testing.assert_array_almost_equal(ld_by_branch['radial1'], full_ld_params[:, n_modes_per_branch:2*n_modes_per_branch])
        np.testing.assert_array_almost_equal(ld_by_branch['axial'], full_ld_params[:, 2*n_modes_per_branch:3*n_modes_per_branch])

        # Test that Lamb-Dicke parameters are related to mode participation factors: eta = k . r_zpf
        mode_pf = chain.calculate_mode_participation_factors()
        np.testing.assert_allclose(full_ld_params, np.einsum('d,dim->im', wavevector, mode_pf), rtol=1e-12, atol=0)


YB_MASS = 170.936
BA_MASS = 137.905
BE_MASS = 9.012
MG_MASS = 24.986
K_355 = TPI / 355e-9


def reference_lamb_dicke(crystal, wavevector_trap):
    """ Independent reference: generalized symmetric eigenproblem K b = w^2 M b (mass-weighted, real). """
    system = crystal._system  # uses the internal Hessian and dimensionless scales
    K = system.potential.hessian(system.equilibrium_positions)
    M = np.diag(np.tile(system.potential.m, 3))
    w2, B = eigh(K, M)
    w = np.sqrt(w2)
    zpf = np.sqrt(const.hbar / (2 * system.scales.mass * system.scales.frequency * w))[np.newaxis, :] * B
    N = system.num_ions
    eta = sum(wavevector_trap[d] * zpf[d * N:(d + 1) * N, :] for d in range(3))
    return w * system.scales.frequency, eta


def rotation_matrix(axis, angle):
    axis = np.asarray(axis, dtype=float) / np.linalg.norm(axis)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * K @ K


class TestModeAnalysisPhysics(unittest.TestCase):

    def test_lamb_dicke_matches_mass_weighted_reference(self):
        """ |eta| and frequencies agree with an independent eigh solution, for single and mixed species. """
        k = K_355 * np.array([1., 1., 1.]) / np.sqrt(3)
        cases = [
            IonChain(3, TPI * 3e6, TPI * 3.3e6, TPI * 0.6e6, YB_MASS, 1),
            IonChain(3, TPI * 3e6, TPI * 3.3e6, TPI * 0.6e6, [YB_MASS, BA_MASS, YB_MASS], 1),
            IonChain(2, TPI * 8e6, TPI * 9e6, TPI * 2e6, [BE_MASS, MG_MASS], 1),
        ]
        for crystal in cases:
            w_ref, eta_ref = reference_lamb_dicke(crystal, k)
            order = np.argsort(crystal.normal_mode_frequencies)
            np.testing.assert_allclose(crystal.normal_mode_frequencies[order], w_ref, rtol=1e-10)
            eta = crystal.calculate_lamb_dicke_parameters(k)[:, order]
            np.testing.assert_allclose(np.abs(eta), np.abs(eta_ref), rtol=1e-6, atol=1e-12)

    def test_two_species_axial_modes_analytic(self):
        """ Two-ion mixed-species axial modes: w^2 = wz^2 (1 + 1/mu -/+ sqrt(1 + 1/mu^2 - 1/mu)), mu = m2 / m1. """
        wz = TPI * 0.6e6
        chain = IonChain(2, TPI * 3e6, TPI * 3.3e6, wz, [YB_MASS, BA_MASS], 1)
        mu = BA_MASS / YB_MASS
        expected = wz * np.sqrt(1 + 1 / mu + np.array([-1, 1]) * np.sqrt(1 + 1 / mu**2 - 1 / mu))
        np.testing.assert_allclose(chain.get_axial_mode_frequencies(), expected, rtol=1e-10)

    def test_lamb_dicke_phase_convention(self):
        """ LD parameters are real, and in each mode the largest-magnitude position component is positive. """
        chain = IonChain(2, TPI * 3e6, TPI * 3.3e6, TPI * 0.6e6, YB_MASS, 1)
        k = K_355 * np.array([0., 0., 1.])
        eta = chain.get_axial_lamb_dicke_parameters(k)
        self.assertTrue(np.isrealobj(eta))
        # COM (lowest axial mode): both ions move in phase, positive
        self.assertTrue(np.all(eta[:, 0] > 0))
        # Stretch: equal magnitude tie broken by the lowest index -> ion 0 positive, ion 1 negative
        self.assertGreater(eta[0, 1], 0)
        self.assertLess(eta[1, 1], 0)
        np.testing.assert_allclose(eta[0, 1], -eta[1, 1], rtol=1e-10)

        # General rule over all modes of a mixed-species chain
        chain = IonChain(3, TPI * 3e6, TPI * 3.3e6, TPI * 0.6e6, [YB_MASS, BA_MASS, YB_MASS], 1)
        pf = chain.calculate_mode_participation_factors()
        self.assertTrue(np.isrealobj(pf))
        flat = pf.reshape(3 * chain.num_ions, -1)
        for n in range(flat.shape[1]):
            column = flat[:, n]
            largest = np.flatnonzero(np.abs(column) >= (1 - 1e-6) * np.abs(column).max())[0]
            self.assertGreater(column[largest], 0)

    def test_principal_axes_rotation(self):
        """ Rotating the trap and the wavevector together leaves eta unchanged; lab-frame factors are consistent. """
        k_trap = K_355 * np.array([0.3, -0.5, 0.8]) / np.linalg.norm([0.3, -0.5, 0.8])
        R = rotation_matrix([1., 2., 0.5], 0.7)
        aligned = IonChain(3, TPI * 3e6, TPI * 3.3e6, TPI * 0.6e6, YB_MASS, 1)
        rotated = IonChain(3, TPI * 3e6, TPI * 3.3e6, TPI * 0.6e6, YB_MASS, 1, principal_axes=R)
        k_lab = R.T @ k_trap
        np.testing.assert_allclose(rotated.calculate_lamb_dicke_parameters(k_lab),
                                   aligned.calculate_lamb_dicke_parameters(k_trap), rtol=1e-9, atol=1e-14)
        pf_lab = rotated.calculate_mode_participation_factors(frame='lab')
        np.testing.assert_allclose(np.einsum('d,dim->im', k_lab, pf_lab),
                                   rotated.calculate_lamb_dicke_parameters(k_lab), rtol=1e-12, atol=1e-14)
        # positions in the lab frame lie along the lab-frame z principal axis
        x, y, z = np.split(rotated.return_equilibrium_positions(dimensionless=True, frame='lab'), 3)
        positions = np.vstack((x, y, z)).T
        np.testing.assert_allclose(np.cross(positions, R[2]), 0, atol=1e-9)
        # Non-normalized but orthogonal rows are accepted
        IonChain(1, TPI * 3e6, TPI * 3.3e6, TPI * 0.6e6, YB_MASS, 1, principal_axes=2 * R)
        with self.assertRaises(IonSimError):
            IonChain(1, TPI * 3e6, TPI * 3.3e6, TPI * 0.6e6, YB_MASS, 1, principal_axes=[[1, 0, 0], [1, 1, 0], [0, 0, 1]])
        with self.assertRaises(IonSimError):
            IonChain(1, TPI * 3e6, TPI * 3.3e6, TPI * 0.6e6, YB_MASS, 1, principal_axes=np.diag([1., 1., -1.]))

    def test_rf_paul_trap_species_scaling(self):
        """ Per-species frequencies: DC axial ~ sqrt(q/m), RF radial ~ q/m with DC defocusing. """
        wx, wy, wz = TPI * 3e6, TPI * 3.3e6, TPI * 0.6e6
        crystal = IonChain(2, wx, wy, wz, [YB_MASS, BA_MASS], 1)
        r = YB_MASS / BA_MASS
        np.testing.assert_allclose(crystal.omega_z[1], np.sqrt(r) * wz, rtol=1e-12)
        np.testing.assert_allclose(crystal.omega_x[1], np.sqrt(r**2 * (wx**2 + 0.5 * wz**2) - 0.5 * r * wz**2), rtol=1e-12)
        np.testing.assert_allclose(crystal.omega_y[1], np.sqrt(r**2 * (wy**2 + 0.5 * wz**2) - 0.5 * r * wz**2), rtol=1e-12)

        # Choosing the other species as the reference gives back the same trap
        swapped = IonChain(2, crystal.omega_x[1], crystal.omega_y[1], crystal.omega_z[1], [BA_MASS, YB_MASS], 1)
        np.testing.assert_allclose([swapped.omega_x[1], swapped.omega_y[1], swapped.omega_z[1]], [wx, wy, wz], rtol=1e-12)
        np.testing.assert_allclose(np.sort(swapped.normal_mode_frequencies), np.sort(crystal.normal_mode_frequencies), rtol=1e-9)

        # Asymmetric DC split must satisfy Laplace, and 'surface' uses the same scaling laws
        surface = IonChain(2, wx, wy, wz, [YB_MASS, BA_MASS], 1, trap_type='surface', dc_radial_split=(0.8, 0.2))
        np.testing.assert_allclose(surface.omega_x[1], np.sqrt(r**2 * (wx**2 + 0.8 * wz**2) - 0.8 * r * wz**2), rtol=1e-12)
        with self.assertRaises(IonSimError):
            IonChain(2, wx, wy, wz, YB_MASS, 1, dc_radial_split=(0.5, 0.6))

        # Custom per-ion frequencies are used as given
        custom = IonChain(2, [wx, 1.1 * wx], [wy, 1.1 * wy], [wz, 0.9 * wz], [YB_MASS, BA_MASS], 1, trap_type='custom')
        np.testing.assert_allclose(custom.omega_z, [wz, 0.9 * wz])
        with self.assertRaises(IonSimError):
            IonChain(2, [wx, wx], wy, wz, YB_MASS, 1)  # arrays require trap_type='custom'

    def test_charges(self):
        """ Charge states enter the Coulomb interaction and the trap scaling. """
        wz = TPI * 0.6e6
        single = IonChain(2, TPI * 3e6, TPI * 3.3e6, wz, 40., 1)
        double = IonChain(2, TPI * 3e6, TPI * 3.3e6, wz, 40., 2)
        np.testing.assert_allclose(double.get_ion_spacing(), 4**(1 / 3) * single.get_ion_spacing(), rtol=1e-9)
        # COM and stretch frequencies are independent of the (common) charge
        np.testing.assert_allclose(double.get_axial_mode_frequencies(), [wz, np.sqrt(3) * wz], rtol=1e-9)

        # Mixed charges: analytic Hessian matches a finite-difference derivative of the force
        mixed = TrappedIonCrystal(3, TPI * 3e6, TPI * 3.3e6, wz, [40., 40., 40.], [1, 2, 1])
        u = np.array([0.1, -0.2, 0.05, 0.3, 0.0, -0.1, -1.2, 0.1, 1.4])
        h = 1e-6
        numerical = np.array([(mixed._system.potential.gradient(u + h * e) - mixed._system.potential.gradient(u - h * e)) / (2 * h) for e in np.eye(9)]).T
        np.testing.assert_allclose(mixed._system.potential.hessian(u), numerical, rtol=1e-6, atol=1e-8)

        with self.assertRaises(IonSimError):
            IonChain(2, TPI * 3e6, TPI * 3.3e6, wz, 40., 0)
        with self.assertRaises(IonSimError):
            IonChain(2, TPI * 3e6, TPI * 3.3e6, wz, 40., [1, -1])

    def test_reindexing_consistency(self):
        """ All per-ion arrays are permuted together and the physics does not depend on the strategy. """
        masses = [BA_MASS, YB_MASS, YB_MASS]
        k = K_355 * np.array([1., 1., 1.]) / np.sqrt(3)
        # reference in the user-supplied ion order
        reference = TrappedIonCrystal(3, TPI * 3e6, TPI * 3.3e6, TPI * 0.6e6, masses, 1, reindexing_strategy='none')
        np.testing.assert_array_equal(reference.ion_indices, [0, 1, 2])
        reference_eta = reference.calculate_lamb_dicke_parameters(k)
        for strategy in ('none', 'distance', 'z_axis'):
            crystal = TrappedIonCrystal(3, TPI * 3e6, TPI * 3.3e6, TPI * 0.6e6, masses, 1, reindexing_strategy=strategy)
            np.testing.assert_allclose(crystal.atomic_masses / const.u, np.array(masses)[crystal.ion_indices])
            # each stored ion keeps the frequencies of its species
            np.testing.assert_allclose(crystal.omega_x, reference.omega_x[crystal.ion_indices])
            np.testing.assert_allclose(crystal.omega_z, reference.omega_z[crystal.ion_indices])
            # the physics does not depend on the strategy, and the modes follow the reindexed ions
            np.testing.assert_allclose(crystal.normal_mode_frequencies, reference.normal_mode_frequencies, rtol=1e-10)
            np.testing.assert_allclose(np.abs(crystal.calculate_lamb_dicke_parameters(k)),
                                       np.abs(reference_eta[crystal.ion_indices]), rtol=1e-8, atol=1e-14)

        # IonChain: the user-supplied order is the order along +z, deterministically
        for order in ([BE_MASS, MG_MASS, BE_MASS], [MG_MASS, BE_MASS, BE_MASS]):
            chain = IonChain(3, TPI * 8e6, TPI * 9e6, TPI * 1e6, order, 1)
            np.testing.assert_allclose(chain.atomic_masses / const.u, order)
            np.testing.assert_array_equal(chain.ion_indices, [0, 1, 2])
            self.assertTrue(np.all(np.diff(chain.return_equilibrium_positions(True)[6:]) > 0))

        # Ties keep the user-supplied order: the axial equilibrium depends only on the charges, so the two end
        # ions of this chain are exactly equidistant from the center
        for masses in ([BA_MASS, YB_MASS, YB_MASS], [YB_MASS, YB_MASS, BA_MASS]):
            crystal = TrappedIonCrystal(3, TPI * 3e6, TPI * 3.3e6, TPI * 0.6e6, masses, [1, 2, 1],
                                        reindexing_strategy='distance')
            np.testing.assert_array_equal(crystal.ion_indices, [1, 0, 2])

    def test_construction_solves_and_results_are_read_only(self):
        """ The constructor solves the problem; results cannot be modified and solver internals are not public. """
        crystal = TrappedIonCrystal(2, TPI * 3e6, TPI * 3.3e6, TPI * 0.6e6, [YB_MASS, BA_MASS], 1,
                                    reindexing_strategy='none')
        self.assertEqual(crystal.normal_mode_frequencies.shape, (6,))
        for name in ('solve_ion_trap_equilibrium', 'reindex_ions', 'reindex_ions_by_z', 'hessian', 'eigvecs',
                     '_ensure_mode_analysis_run'):
            self.assertFalse(hasattr(crystal, name), name)

        # Returned result arrays are copies
        participation = crystal.calculate_mode_participation_factors()
        participation[:] = 0
        self.assertGreater(np.max(np.abs(crystal.calculate_mode_participation_factors())), 0)

        # positions_guess (dimensionless, user ion order) selects the configuration: put ion 0 at positive z
        guess = np.array([0, 0, 0, 0, 0.5, -0.5])
        flipped = TrappedIonCrystal(2, TPI * 3e6, TPI * 3.3e6, TPI * 0.6e6, [YB_MASS, BA_MASS], 1,
                                    reindexing_strategy='none', positions_guess=guess)
        self.assertGreater(flipped.return_equilibrium_positions(True)[4], 0)
        self.assertLess(crystal.return_equilibrium_positions(True)[4], 0)
        np.testing.assert_allclose(flipped.normal_mode_frequencies, crystal.normal_mode_frequencies, rtol=1e-10)
        with self.assertRaises(IonSimError):
            TrappedIonCrystal(2, TPI * 3e6, TPI * 3.3e6, TPI * 0.6e6, YB_MASS, 1, positions_guess=np.zeros(4))

        # A chain beyond the zigzag transition fails at construction
        with self.assertRaises(IonSimError):
            IonChain(6, TPI * 1.0e6, TPI * 1.1e6, TPI * 0.8e6, YB_MASS, 1)

    def test_build_mode_dofs(self):
        chain = IonChain(3, TPI * 3e6, TPI * 3.3e6, TPI * 0.6e6, YB_MASS, 1)
        modes = chain.build_mode_DOFs(list(range(9)), 4)
        self.assertEqual(len(modes), 9)
        for mode, frequency in zip(modes, chain.normal_mode_frequencies):
            self.assertEqual(len(mode.energy_levels), 4)
            np.testing.assert_allclose(mode.energy_levels[1].energy - mode.energy_levels[0].energy, frequency, rtol=1e-12)
        branch_modes = chain.build_mode_DOFs_from_branch('radial0', [0, 2], [3, 5])
        self.assertEqual([len(m.energy_levels) for m in branch_modes], [3, 5])
        np.testing.assert_allclose(branch_modes[1].energy_levels[1].energy - branch_modes[1].energy_levels[0].energy,
                                   chain.get_radial_mode_frequencies('radial0')[2], rtol=1e-12)
        with self.assertRaises(IonSimError):
            chain.build_mode_DOFs([0, 1, 2], [3, 4])
        with self.assertRaises(ValueError):
            chain.build_mode_DOFs_from_branch('w', [0], 3)
        self.assertEqual([m.name for m in modes[:2]], ['mode 0', 'mode 1'])
        self.assertEqual([m.name for m in branch_modes], ['mode 0', 'mode 2'])   # global indices of radial0 modes 0, 2
        self.assertEqual([m.name for m in chain.build_mode_DOFs_from_branch('axial', [1], 2)], ['mode 7'])
        for bad_indices in ([9], [-1], [0.5]):
            with self.subTest(mode_indices=bad_indices), self.assertRaises(IonSimError):
                chain.build_mode_DOFs(bad_indices, 2)

    def test_global_mode_index(self):
        """ (branch, index in branch) -> global index: x, y, z blocks of N in ascending frequency (branch_sorted). """
        chain = IonChain(3, TPI * 3e6, TPI * 3.3e6, TPI * 0.6e6, YB_MASS, 1)
        self.assertEqual([chain.get_global_mode_index(branch, j) for branch in BranchType for j in range(3)], list(range(9)))
        np.testing.assert_array_equal(chain.normal_mode_frequencies[[chain.get_global_mode_index('axial', j) for j in range(3)]],
                                      chain.get_axial_mode_frequencies())
        with self.assertRaises(IonSimError):
            chain.get_global_mode_index('axial', 3)

    def test_lamb_dicke_parameters_for_ions_and_modes(self):
        """ The requested sub-matrix of calculate_lamb_dicke_parameters, rows and columns in the requested order. Rows are
            stored ion indices: with 'distance' reindexing the center ion is stored first, and ion_indices maps back. """
        k = TPI / 729e-9 * np.array([0.3, 0.2, 0.9]) / np.linalg.norm([0.3, 0.2, 0.9])   # arbitrary lab-frame wavevector
        crystal = TrappedIonCrystal(3, TPI * 3e6, TPI * 3.2e6, TPI * 0.5e6, [YB_MASS, BA_MASS, YB_MASS], 1)   # 'distance'
        self.assertFalse(np.array_equal(crystal.ion_indices, np.arange(3)))
        full = crystal.calculate_lamb_dicke_parameters(k)
        ion_indices, mode_indices = [2, 0], [7, 1, 8, 7]                      # any order; repeats allowed
        eta = crystal.get_lamb_dicke_parameters_for_ions_and_modes(ion_indices, mode_indices, k)
        np.testing.assert_array_equal(eta, full[np.ix_(ion_indices, mode_indices)])
        # the Ba+ ion (user-supplied index 1) is stored at the row where ion_indices == 1, and has the Ba+ mass
        ba_row = int(np.flatnonzero(crystal.ion_indices == 1)[0])
        self.assertAlmostEqual(crystal.atomic_masses[ba_row] / const.value('atomic mass constant'), BA_MASS, places=6)
        for ions, modes in (([3], [0]), ([0], [9]), ([0.], [0]), ([[0]], [0])):
            with self.subTest(ions=ions, modes=modes), self.assertRaises(IonSimError):
                crystal.get_lamb_dicke_parameters_for_ions_and_modes(ions, modes, k)

    def test_branch_types(self):
        """ radial0 / radial1 / axial map to the x / y / z principal axes; strings and members are interchangeable. """
        wx, wy, wz = TPI * 3e6, TPI * 3.3e6, TPI * 0.6e6
        chain = IonChain(3, wx, wy, wz, YB_MASS, 1)
        self.assertEqual([branch.axis for branch in BranchType], [0, 1, 2])
        self.assertEqual([branch.is_radial for branch in BranchType], [True, True, False])

        # The highest mode of each branch is the COM mode, at the trap frequency along that principal axis
        np.testing.assert_allclose(chain.get_radial_mode_frequencies(BranchType.RADIAL0)[-1], wx, rtol=1e-9)
        np.testing.assert_allclose(chain.get_radial_mode_frequencies('radial1')[-1], wy, rtol=1e-9)
        np.testing.assert_allclose(chain.get_axial_mode_frequencies()[0], wz, rtol=1e-9)

        # Each branch's modes move the ions only along its own principal axis
        participation = chain.get_mode_participation_factors_by_branch()
        full = chain.calculate_mode_participation_factors()
        for branch in BranchType:
            self.assertIs(participation[branch], participation[str(branch)])
            modes = chain._branch_slice(branch)
            other_axes = [axis for axis in range(3) if axis != branch.axis]
            np.testing.assert_allclose(full[other_axes][:, :, modes], 0, atol=1e-12 * np.max(np.abs(full)))

        self.assertEqual(chain.get_mode_properties_by_branch('axial', 0)['branch'], BranchType.AXIAL)

    def test_find_axial_frequency_for_separation(self):
        chain = IonChain(2, TPI * 3e6, TPI * 3.3e6, TPI * 0.3e6, [YB_MASS, BA_MASS], 1)
        target = chain.get_two_central_ion_separation()
        wz = chain.find_axial_frequency_for_desired_central_ion_separation(target, bounds=(0.1e6, 0.5e6))
        np.testing.assert_allclose(wz, TPI * 0.3e6, rtol=1e-6)


class TestInterchainModeCoupling(unittest.TestCase):
    """ compute_interchain_mode_coupling(_matrix): Coulomb coupling Omega[l, l'] between the normal modes of two
        separately trapped crystals. """
    WX, WY, WZ = TPI * 3e6, TPI * 3.3e6, TPI * 0.6e6   # no accidental mode degeneracies for 2- and 3-ion chains

    def _chain(self, num_ions=2, masses=YB_MASS, principal_axes=None):
        return IonChain(num_ions, self.WX, self.WY, self.WZ, masses, 1, principal_axes=principal_axes)

    @staticmethod
    def _rotation(axis, angle):
        """ Rotation matrix about a unit axis (Rodrigues). """
        axis = np.asarray(axis, dtype=float) / np.linalg.norm(axis)
        K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
        return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * K @ K

    @staticmethod
    def _pair_coupling(u1, u2, separation):
        """ u1^T D(separation) u2 for two singly charged ions, D = C/|d|^3 (1 - 3 e e^T). """
        C = const.e ** 2 / (4 * np.pi * const.epsilon_0)
        d = np.linalg.norm(separation)
        e = np.asarray(separation) / d
        return C / d ** 3 * (u1 @ u2 - 3 * (u1 @ e) * (u2 @ e))

    def test_two_ion_closed_form(self):
        """ Two-ion chains: Omega_COM = |A + B| / (m w_COM), Omega_tilt = |A - B| / (m w_tilt), with A the coupling of
            the two directly facing ion pairs and B the mean of the two offset pairs (separations d e_d -/+ s e_z). """
        chain = self._chain()
        mass = chain.atomic_masses[0]
        s = chain.get_ion_spacing()[0]
        e_z = np.array([0., 0., 1.])
        for label, distance in (('side-by-side', np.array([29e-6, 0., 0.])), ('head-to-tail', np.array([0., 0., 40e-6]))):
            for branch, u in (('radial0', np.array([1., 0., 0.])), ('radial1', np.array([0., 1., 0.]))):
                with self.subTest(geometry=label, branch=branch):
                    A = self._pair_coupling(u, u, distance)
                    B = 0.5 * (self._pair_coupling(u, u, distance - s * e_z) + self._pair_coupling(u, u, distance + s * e_z))
                    com = chain.get_global_mode_index(branch, 1)    # highest radial mode of the branch
                    tilt = chain.get_global_mode_index(branch, 0)
                    w = chain.normal_mode_frequencies
                    omega_com = compute_interchain_mode_coupling(chain, chain, com, com, distance)
                    omega_tilt = compute_interchain_mode_coupling(chain, chain, tilt, tilt, distance)
                    self.assertIsInstance(omega_com, complex)
                    np.testing.assert_allclose(abs(omega_com), abs(A + B) / (mass * w[com]), rtol=1e-9)
                    np.testing.assert_allclose(abs(omega_tilt), abs(A - B) / (mass * w[tilt]), rtol=1e-9)

    def test_point_charge_limit(self):
        """ Far apart, the COM-COM coupling approaches the point-charge result |f| n q^2 / (4 pi eps0 m w d^3), with
            f = 1 - 3 (u . e_d)^2 for COM motion along u. """
        n = 3
        chain = self._chain(n)
        d = 2e-3
        C = const.e ** 2 / (4 * np.pi * const.epsilon_0)
        e_d = np.array([1., 0., 0.])
        for branch, u in (('radial0', np.array([1., 0., 0.])), ('radial1', np.array([0., 1., 0.])),
                          ('axial', np.array([0., 0., 1.]))):
            with self.subTest(branch=branch):
                com = chain.get_global_mode_index(branch, n - 1 if branch != 'axial' else 0)
                f = 1 - 3 * (u @ e_d) ** 2
                expected = abs(f) * n * C / (chain.atomic_masses[0] * chain.normal_mode_frequencies[com] * d ** 3)
                omega = compute_interchain_mode_coupling(chain, chain, com, com, d * e_d)
                np.testing.assert_allclose(abs(omega), expected, rtol=1e-4)

    def test_internal_mode_coupling_falls_faster_than_com(self):
        """ Internal (non-COM) modes carry no net dipole: their coupling falls off faster than 1/d^3. """
        chain = self._chain(2)
        com, tilt = chain.get_global_mode_index('radial0', 1), chain.get_global_mode_index('radial0', 0)
        e_d = np.array([1., 0., 0.])
        omega = {d: compute_interchain_mode_coupling_matrix(chain, chain, d * e_d) for d in (50e-6, 100e-6)}
        com_ratio = abs(omega[50e-6][com, com] / omega[100e-6][com, com])
        tilt_ratio = abs(omega[50e-6][tilt, tilt] / omega[100e-6][tilt, tilt])
        np.testing.assert_allclose(com_ratio, 8, rtol=2e-2)     # ~1/d^3
        np.testing.assert_allclose(tilt_ratio, 32, rtol=5e-2)   # ~1/d^5

    def test_rotation_invariance(self):
        """ Rotating both crystals' principal axes and the distance vector by the same rotation leaves Omega unchanged. """
        chain1, chain2 = self._chain(2), self._chain(3, masses=[YB_MASS, BA_MASS, YB_MASS])
        distance = np.array([25e-6, 10e-6, 5e-6])
        reference = compute_interchain_mode_coupling_matrix(chain1, chain2, distance)
        R = self._rotation([0.3, -0.5, 0.8], 0.7)                # lab_new = R @ lab_old
        rotated1 = self._chain(2, principal_axes=chain1.principal_axes @ R.T)
        rotated2 = self._chain(3, masses=[YB_MASS, BA_MASS, YB_MASS], principal_axes=chain2.principal_axes @ R.T)
        rotated = compute_interchain_mode_coupling_matrix(rotated1, rotated2, R @ distance)
        np.testing.assert_allclose(rotated, reference, rtol=1e-7, atol=1e-9 * np.max(np.abs(reference)))

    def test_exchange_symmetry_and_wrapper(self):
        """ Omega(chain1, chain2, d)[l, l'] = Omega(chain2, chain1, -d)[l', l]; the single-element function returns the
            matching matrix element; the matrix has shape (3 N1, 3 N2) and is complex. """
        chain1, chain2 = self._chain(2), self._chain(3, masses=[YB_MASS, BA_MASS, YB_MASS])
        distance = np.array([30e-6, -8e-6, 12e-6])
        forward = compute_interchain_mode_coupling_matrix(chain1, chain2, distance)
        backward = compute_interchain_mode_coupling_matrix(chain2, chain1, -distance)
        self.assertEqual(forward.shape, (chain1.num_modes, chain2.num_modes))
        self.assertTrue(np.iscomplexobj(forward))
        np.testing.assert_allclose(forward, backward.T, rtol=1e-12, atol=1e-12 * np.max(np.abs(forward)))
        self.assertEqual(compute_interchain_mode_coupling(chain1, chain2, 4, 7, distance), complex(forward[4, 7]))

    def test_center_of_mass_displacement(self):
        """ The distance vector is between the chains' centers of mass: for a mixed-species chain (whose center of mass
            is off the trap center), only the COM-to-COM vector matters, not the trap origins. """
        mixed = self._chain(2, masses=[YB_MASS, BA_MASS])
        self.assertGreater(abs(mixed.get_trap_frame_center_of_mass_position()[2]), 1e-9)
        com = mixed.get_global_mode_index('radial0', 1)
        distance = np.array([40e-6, 0., 0.])
        omega = compute_interchain_mode_coupling(mixed, mixed, com, com, distance)
        # Same physical arrangement built by hand: both chains' ions relative to their own centers of mass
        positions = mixed.return_equilibrium_positions(dimensionless=False, frame='lab').reshape(3, 2)
        com_position = positions @ mixed.atomic_masses / np.sum(mixed.atomic_masses)
        relative = positions - com_position[:, np.newaxis]
        pf = mixed.calculate_mode_participation_factors(frame='lab')[:, :, com]
        C = const.e ** 2 / (4 * np.pi * const.epsilon_0)
        expected = 0.
        for i in range(2):
            for j in range(2):
                d_ij = (distance + relative[:, j]) - relative[:, i]
                e_ij = d_ij / np.linalg.norm(d_ij)
                D = C / np.linalg.norm(d_ij) ** 3 * (np.eye(3) - 3 * np.outer(e_ij, e_ij))
                expected += pf[:, i] @ D @ pf[:, j]
        np.testing.assert_allclose(omega.real, 2 * expected / const.hbar, rtol=1e-12)
        self.assertEqual(omega.imag, 0.)

    def test_center_of_mass_frames(self):
        """ Trap- and lab-frame centers of mass are related by the principal-axes rotation; for a mixed-species chain the
            center of mass is mass-weighted (off the trap center, toward the heavier ion). """
        R = self._rotation([0.2, 0.9, -0.4], 1.1)
        crystal = self._chain(2, masses=[YB_MASS, BA_MASS], principal_axes=R)
        trap_com = crystal.get_trap_frame_center_of_mass_position()
        lab_com = crystal.get_lab_frame_center_of_mass_position()
        self.assertEqual(trap_com.shape, (3,))
        np.testing.assert_allclose(lab_com, crystal.trap_to_lab_frame(trap_com), rtol=1e-12, atol=1e-18)
        z = crystal.return_equilibrium_positions(dimensionless=False).reshape(3, 2)[2]
        masses = crystal.atomic_masses
        np.testing.assert_allclose(trap_com[2], z @ masses / np.sum(masses), rtol=1e-12)
        heavier = int(np.argmax(masses))
        self.assertGreater(trap_com[2] * z[heavier], 0)    # pulled toward the heavier (Yb) ion

    def test_input_validation(self):
        chain = self._chain(2)
        for bad_vector in ([1e-5, 0.], [[1e-5, 0., 0.]], 1e-5):
            with self.subTest(vector=bad_vector), self.assertRaises(IonSimError):
                compute_interchain_mode_coupling_matrix(chain, chain, bad_vector)
        with self.assertRaises(IonSimError):   # coincident ions (chains on top of each other)
            compute_interchain_mode_coupling_matrix(chain, chain, np.zeros(3))
        for bad_index in (6, -1):
            with self.subTest(index=bad_index), self.assertRaises(IonSimError):
                compute_interchain_mode_coupling(chain, chain, bad_index, 0, [30e-6, 0., 0.])
        crystal = TrappedIonCrystal(2, self.WX, self.WY, self.WZ, YB_MASS, 1)   # general crystals: not supported yet
        for args in ((crystal, chain), (chain, crystal)):
            with self.subTest(types=[type(a).__name__ for a in args]), self.assertRaises(IonSimError):
                compute_interchain_mode_coupling_matrix(*args, [30e-6, 0., 0.])
            with self.subTest(types=[type(a).__name__ for a in args]), self.assertRaises(IonSimError):
                compute_interchain_mode_coupling(*args, 0, 0, [30e-6, 0., 0.])


if __name__ == '__main__':
    # Run the unit tests
    unittest.main()
