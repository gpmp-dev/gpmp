import math
import unittest
from types import SimpleNamespace

import numpy as np
from scipy import special

import gpmp.kernel as kernel
import gpmp.num as gnp
import gpmp as gp
from gpmp.dataloader import Dataset, DataLoader


def _to_numpy(x):
    if hasattr(x, "detach"):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def _backend_name():
    return type(gnp.asarray([0.0])).__module__.split(".")[0]


def _sample_inputs():
    x = gnp.asarray(
        [
            [0.0, 0.0],
            [0.2, 0.7],
            [0.9, 0.1],
        ]
    )
    y = gnp.asarray(
        [
            [0.1, 0.4],
            [0.8, 0.5],
        ]
    )
    param = gnp.asarray([math.log(1.7), math.log(1.3), math.log(0.8)])
    return x, y, param


def _constant_mean(x, param):
    return gnp.ones((x.shape[0], 1))


def _parameterized_constant_mean(x, param):
    return gnp.ones((x.shape[0], 1)) * param[0]


def _continuous_matern_covariance(x, y, covparam, pairwise=False):
    return kernel.matern_covariance(x, y, covparam, pairwise=pairwise)


def _matern32_covariance(x, y, covparam, pairwise=False):
    return kernel.maternp_covariance(x, y, 1, covparam, pairwise=pairwise)


def _with_lognu(param, nu):
    return gnp.concatenate((param[:1], gnp.asarray([math.log(nu)]), param[1:]))


class TestMatern(unittest.TestCase):
    def test_closed_half_integer_kernels_match_maternp_kernel(self):
        h = gnp.asarray([0.0, 0.2, 0.7, 1.5])
        cases = [
            (kernel.matern12_kernel, 0),
            (kernel.matern32_kernel, 1),
            (kernel.matern52_kernel, 2),
        ]
        for closed_form, p in cases:
            with self.subTest(p=p):
                actual = closed_form(h)
                expected = kernel.maternp_kernel(p, h)
                self.assertTrue(np.allclose(_to_numpy(actual), _to_numpy(expected)))

    def test_matern_kernel_scalar_value(self):
        actual = kernel.matern_kernel(1.5, 0.2)
        if _backend_name() == "numpy":
            self.assertTrue(np.isscalar(actual))
        else:
            self.assertEqual(actual.shape, ())

    def test_matern_matches_existing_half_integer_covariance(self):
        x, y, param = _sample_inputs()
        for p in (0, 1, 2):
            nu = p + 0.5
            param_nu = _with_lognu(param, nu)
            expected_self = kernel.maternp_covariance(x, None, p, param)
            actual_self = kernel.matern_covariance(x, None, param_nu)
            self.assertTrue(
                np.allclose(
                    _to_numpy(actual_self),
                    _to_numpy(expected_self),
                    rtol=1e-10,
                    atol=1e-12,
                )
            )

            expected_cross = kernel.maternp_covariance(x, y, p, param)
            actual_cross = kernel.matern_covariance(x, y, param_nu)
            self.assertTrue(
                np.allclose(
                    _to_numpy(actual_cross),
                    _to_numpy(expected_cross),
                    rtol=1e-10,
                    atol=1e-12,
                )
            )

    def test_matern_pairwise_shape_and_self_value(self):
        x, y, param = _sample_inputs()
        param_nu = _with_lognu(param, 1.3)
        pair_x = x[:2]
        pair_y = y
        k_pair = kernel.matern_covariance(
            pair_x, pair_y, param_nu, pairwise=True
        )
        self.assertEqual(k_pair.shape, (2,))

        k_self_pair = kernel.matern_covariance(
            x, None, param_nu, pairwise=True
        )
        sigma2 = gnp.exp(param[0])
        self.assertTrue(
            np.allclose(
                _to_numpy(k_self_pair),
                _to_numpy(sigma2 * gnp.ones((x.shape[0],))),
            )
        )

    def test_matern_self_diagonal_includes_only_nugget(self):
        x, _, param = _sample_inputs()
        param_nu = _with_lognu(param, 1.3)
        k = kernel.matern_covariance(x, None, param_nu)
        sigma2 = gnp.exp(param[0])
        nugget = 10.0 * sigma2 * gnp.finfo(gnp.float64).eps
        expected_diag = sigma2 + nugget
        self.assertTrue(
            np.allclose(
                np.diag(_to_numpy(k)),
                _to_numpy(expected_diag) * np.ones(x.shape[0]),
            )
        )

    def test_matern_auto_matches_reference_below_uniform_threshold(self):
        q = gnp.asarray(np.linspace(0.0, 8.0, 20))
        reference = gnp.matern_correlation_from_squared_distance(
            q, 20.3, large_nu_method="quadrature"
        )
        automatic = gnp.matern_correlation_from_squared_distance(q, 20.3)
        if _backend_name() == "torch":
            self.assertTrue(
                np.allclose(
                    _to_numpy(automatic),
                    _to_numpy(reference),
                    rtol=1.0e-10,
                    atol=5.0e-12,
                )
            )
        else:
            self.assertTrue(
                np.allclose(
                    _to_numpy(automatic),
                    _to_numpy(reference),
                    rtol=0.0,
                    atol=0.0,
                )
            )

    @unittest.skipUnless(_backend_name() == "numpy", "NumPy-only large-nu check")
    def test_matern_numpy_explicit_uniform_requires_eligible_nu(self):
        with self.assertRaisesRegex(ValueError, "requires scalar nu >= 70"):
            gnp.matern_correlation_from_squared_distance(
                gnp.asarray([0.0, 1.0]),
                69.9,
                large_nu_method="uniform_asymptotic",
            )
        with self.assertRaisesRegex(ValueError, "requires scalar nu >= 70"):
            gnp.matern_correlation_from_squared_distance(
                gnp.asarray([0.0, 1.0]),
                gnp.asarray([70.0, 71.0]),
                large_nu_method="uniform_asymptotic",
            )

    @unittest.skipUnless(_backend_name() == "numpy", "NumPy-only large-nu check")
    def test_matern_numpy_auto_switch_matches_scipy(self):
        q = gnp.asarray([1.0e-4, 0.01, 0.1, 1.0, 10.0])
        for nu_value in (69.9, 70.0, 70.1):
            with self.subTest(nu=nu_value):
                automatic = gnp.matern_correlation_from_squared_distance(q, nu_value)
                scipy_value = gnp.matern_correlation_from_squared_distance(
                    q, nu_value, large_nu_method="quadrature"
                )
                self.assertTrue(
                    np.allclose(
                        _to_numpy(automatic),
                        _to_numpy(scipy_value),
                        rtol=5.0e-11,
                        atol=5.0e-13,
                    )
                )

    @unittest.skipUnless(_backend_name() == "numpy", "NumPy-only large-nu check")
    def test_matern_numpy_uniform_large_nu_matches_reference(self):
        q = gnp.asarray([1.0e-4, 0.01, 0.1, 1.0, 10.0])
        expected = np.asarray(
            [
                0.9999499010571133,
                0.9950025342525368,
                0.9511365123501992,
                0.6060757316287829,
                0.006838742669688495,
            ]
        )
        for method in ("auto", "uniform_asymptotic"):
            with self.subTest(method=method):
                actual = gnp.matern_correlation_from_squared_distance(
                    q, 500.0, large_nu_method=method
                )
                self.assertTrue(
                    np.allclose(
                        _to_numpy(actual), expected, rtol=5.0e-11, atol=5.0e-13
                    )
                )

    @unittest.skipUnless(_backend_name() == "numpy", "NumPy-only large-nu check")
    def test_matern_numpy_large_nu_repair_is_finite(self):
        q = gnp.asarray([0.0, 1.0e-8, 1.0e-4, 1.0e-2, 0.1, 1.0, 10.0, 100.0])
        for method in ("auto", "quadrature"):
            with self.subTest(method=method):
                actual = gnp.matern_correlation_from_squared_distance(
                    q, 500.0, large_nu_method=method
                )
                actual_np = _to_numpy(actual)
                self.assertTrue(np.all(np.isfinite(actual_np)))
                self.assertTrue(np.all(actual_np >= 0.0))
                self.assertTrue(np.all(actual_np <= 1.0))
                self.assertEqual(actual_np[0], 1.0)

    def test_matern_initial_guess_inserts_dimension_dependent_lognu(self):
        x, _, _ = _sample_inputs()
        z = gnp.asarray([[0.0], [1.0], [0.2]])
        model = gp.Model(_constant_mean, _continuous_matern_covariance)

        covparam = kernel.anisotropic_parameters_initial_guess_matern(model, x, z)

        d = x.shape[1]
        self.assertEqual(covparam.shape, (d + 2,))
        self.assertTrue(np.allclose(_to_numpy(gnp.exp(covparam[1])), 0.5 * d))

    def test_matern_initial_guess_caps_effective_dimension_for_lognu(self):
        x = gnp.asarray(np.arange(75.0).reshape(3, 25) / 75.0)
        z = gnp.asarray([[0.0], [1.0], [0.2]])
        model = gp.Model(_constant_mean, _continuous_matern_covariance)

        covparam = kernel.anisotropic_parameters_initial_guess_matern(model, x, z)

        self.assertEqual(covparam.shape, (x.shape[1] + 2,))
        self.assertTrue(np.allclose(_to_numpy(gnp.exp(covparam[1])), 10.0))

    def test_matern_initial_guess_rejects_zero_coordinate_range(self):
        x = gnp.asarray([[0.0, 1.0], [0.2, 1.0], [0.9, 1.0]])
        z = gnp.asarray([[0.0], [1.0], [0.2]])
        model = gp.Model(_constant_mean, _continuous_matern_covariance)

        with self.assertRaises(ValueError):
            kernel.anisotropic_parameters_initial_guess_matern(model, x, z)

    def test_matern_constant_mean_initial_guess_returns_mean_and_lognu(self):
        x, _, _ = _sample_inputs()
        z = gnp.asarray([[0.0], [1.0], [0.2]])
        model = gp.Model(_constant_mean, _continuous_matern_covariance)

        meanparam, covparam = (
            kernel.anisotropic_parameters_initial_guess_matern_constant_mean(
                model, x, z
            )
        )

        d = x.shape[1]
        self.assertEqual(meanparam.shape, (1,))
        self.assertEqual(covparam.shape, (d + 2,))
        self.assertTrue(np.allclose(_to_numpy(gnp.exp(covparam[1])), 0.5 * d))

    def test_matern_constant_mean_initial_guess_with_dataloader(self):
        x, _, _ = _sample_inputs()
        z = gnp.asarray([[0.0], [1.0], [0.2]])
        loader = DataLoader(Dataset(x, z), batch_size=2, shuffle=False)
        model = gp.Model(_constant_mean, kernel.matern_covariance)

        meanparam, covparam = (
            kernel.anisotropic_parameters_initial_guess_matern_constant_mean(
                model, dataloader=loader
            )
        )

        d = x.shape[1]
        self.assertEqual(meanparam.shape, (1,))
        self.assertEqual(covparam.shape, (d + 2,))
        self.assertTrue(np.allclose(_to_numpy(gnp.exp(covparam[1])), 0.5 * d))

    def test_generic_selection_requires_covparam0_or_initializer(self):
        x, _, _ = _sample_inputs()
        z = gnp.asarray([[0.0], [1.0], [0.2]])
        model = gp.Model(
            _constant_mean, kernel.matern_covariance, meantype="linear_predictor"
        )

        def criterion(_model, covparam, _x, _z):
            return gnp.sum(covparam**2)

        with self.assertRaisesRegex(ValueError, "covparam0 or covparam_initial_guess"):
            kernel.select_parameters_with_criterion(
                model,
                criterion,
                x,
                z,
                info=True,
                method_options={"maxiter": 1},
            )

    def test_sigma2_rho_reml_uses_standard_initial_guess(self):
        x, _, _ = _sample_inputs()
        z = gnp.asarray([[0.0], [1.0], [0.2]])
        model = gp.Model(
            _constant_mean, _matern32_covariance, meantype="linear_predictor"
        )

        _, info = kernel.select_parameters_sigma2_rho_with_reml(
            model,
            x,
            z,
            info=True,
            method_options={"maxiter": 1},
        )

        d = x.shape[1]
        self.assertEqual(info["covparam0"].shape, (d + 1,))

    def test_sigma2_nu_rho_reml_uses_matern_initial_guess(self):
        x, _, _ = _sample_inputs()
        z = gnp.asarray([[0.0], [1.0], [0.2]])
        model = gp.Model(
            _constant_mean, kernel.matern_covariance, meantype="linear_predictor"
        )

        _, info = kernel.select_parameters_sigma2_nu_rho_with_reml(
            model,
            x,
            z,
            info=True,
            method_options={"maxiter": 1},
        )

        d = x.shape[1]
        self.assertEqual(info["covparam0"].shape, (d + 2,))

    def test_sigma2_nu_rho_ml_constant_mean_uses_matern_initial_guess(self):
        x, _, _ = _sample_inputs()
        z = gnp.asarray([0.0, 1.0, 0.2])
        model = gp.Model(
            _parameterized_constant_mean,
            kernel.matern_covariance,
            meantype="parameterized",
        )

        _, info = kernel.select_parameters_sigma2_nu_rho_constant_mean_with_ml(
            model,
            x,
            z,
            info=True,
            method_options={"maxiter": 1},
        )

        d = x.shape[1]
        self.assertEqual(info["covparam0"].shape, (d + 2,))

    def test_diagnosis_requires_model_type_or_param_obj(self):
        _, _, param = _sample_inputs()
        model = gp.Model(_constant_mean, _matern32_covariance)
        model.covparam = param
        info = SimpleNamespace(
            success=True,
            best_value_returned=True,
            nfev=1,
            total_time=0.0,
            initial_params=param,
            fun=0.0,
            bounds=None,
            selection_criterion=lambda _p: (_ for _ in ()).throw(
                RuntimeError("criterion should not be called")
            ),
        )

        with self.assertRaisesRegex(ValueError, "model_type or param_obj"):
            gp.modeldiagnosis.modeldiagnosis_init(model, None, info)
        with self.assertRaisesRegex(ValueError, "Unknown model type"):
            gp.modeldiagnosis.modeldiagnosis_init(model, "unknown", info)

    def test_old_selection_names_are_not_exported(self):
        old_names = [
            "select_parameters_with_reml",
            "update_parameters_with_reml",
            "select_parameters_with_remap",
            "update_parameters_with_remap",
            "select_parameters_with_ml_constant_mean",
            "update_parameters_with_ml_constant_mean",
        ]
        for name in old_names:
            self.assertFalse(hasattr(kernel, name), name)

    @unittest.skipUnless(_backend_name() == "torch", "Torch-only gradient check")
    def test_matern_torch_gradient_wrt_lognu_matches_finite_difference(self):
        import torch

        x, y, param = _sample_inputs()
        lognu = torch.tensor(math.log(1.3), dtype=torch.float64, requires_grad=True)
        param_nu = torch.cat((param[:1], lognu.reshape(1), param[1:]))
        k = kernel.matern_covariance(x, y, param_nu)
        objective = k.sum()
        objective.backward()
        actual = float(lognu.grad.detach())

        def f(lognu_value):
            param_ = torch.cat(
                (
                    param[:1],
                    torch.tensor([lognu_value], dtype=torch.float64),
                    param[1:],
                )
            )
            return float(
                kernel.matern_covariance(x, y, param_).sum().detach()
            )

        h = 1.0e-5
        expected = (f(math.log(1.3) + h) - f(math.log(1.3) - h)) / (2.0 * h)
        self.assertLessEqual(
            abs(actual - expected), 1.0e-5 + 1.0e-5 * abs(expected)
        )

    @unittest.skipUnless(_backend_name() == "torch", "Torch-only diagonal gradient check")
    def test_matern_torch_self_diagonal_has_zero_nu_and_range_gradients(self):
        import torch

        x, _, _ = _sample_inputs()
        log_sigma2 = torch.tensor(0.0, dtype=torch.float64, requires_grad=True)
        lognu = torch.tensor(math.log(1.3), dtype=torch.float64, requires_grad=True)
        loginvrho = torch.tensor([0.2, -0.1], dtype=torch.float64, requires_grad=True)
        param = torch.cat((log_sigma2.reshape(1), lognu.reshape(1), loginvrho))

        k = kernel.matern_covariance(x, None, param)
        torch.diag(k).sum().backward()

        self.assertTrue(torch.allclose(loginvrho.grad, torch.zeros_like(loginvrho.grad)))
        self.assertTrue(
            torch.allclose(
                lognu.grad, torch.zeros_like(lognu.grad), atol=1e-12, rtol=0.0
            )
        )
        self.assertIsNotNone(log_sigma2.grad)

    @unittest.skipUnless(_backend_name() == "torch", "Torch-only quadrature check")
    def test_matern_torch_near_zero_integer_nu_matches_scipy(self):
        import torch

        z = np.geomspace(1.0e-12, 1.0e-4, 17)
        for nu_value in (0.86, 1.0, 1.14, 2.0, 20.0, 40.0):
            with self.subTest(nu=nu_value):
                q_np = z**2 / (2.0 * nu_value)
                q = torch.tensor(q_np, dtype=torch.float64)
                actual = gnp.matern_correlation_from_squared_distance(q, nu_value)
                log_expected = (
                    (1.0 - nu_value) * math.log(2.0)
                    - special.gammaln(nu_value)
                    + nu_value * np.log(z)
                    - z
                    + np.log(special.kve(nu_value, z))
                )
                expected = np.exp(log_expected)
                finite = np.isfinite(expected)
                actual_np = _to_numpy(actual)
                self.assertTrue(np.all(np.isfinite(actual_np)))
                self.assertTrue(
                    np.allclose(
                        actual_np[finite],
                        expected[finite],
                        rtol=5.0e-11,
                        atol=5.0e-13,
                    )
                )
                self.assertTrue(
                    np.allclose(actual_np[~finite], 1.0, rtol=0.0, atol=1.0e-8)
                )

        nu_value = 2.0
        z_t = torch.tensor([1.0e-12, 1.0e-10, 1.0e-8], dtype=torch.float64)
        q = (z_t.square() / (2.0 * nu_value)).requires_grad_()
        nu = torch.tensor(nu_value, dtype=torch.float64, requires_grad=True)
        value = gnp.matern_correlation_from_squared_distance(q, nu)
        grad_q, grad_nu = torch.autograd.grad(value.sum(), (q, nu))
        self.assertTrue(
            torch.allclose(grad_q, -torch.ones_like(grad_q), rtol=2.0e-9, atol=2.0e-11)
        )
        self.assertTrue(torch.isfinite(grad_nu))

        tiny_q = torch.tensor([0.5e-200], dtype=torch.float64)
        tiny_value = gnp.matern_correlation_from_squared_distance(tiny_q, 1.0)
        self.assertTrue(torch.isfinite(tiny_value).all())
        self.assertTrue(
            torch.allclose(tiny_value, torch.ones_like(tiny_value), atol=1.0e-12)
        )
        with self.assertRaisesRegex(ValueError, "supported quadrature interval"):
            gnp.matern_correlation_from_squared_distance(
                tiny_q,
                1.0,
                large_nu_method="quadrature",
            )

    @unittest.skipUnless(_backend_name() == "torch", "Torch-only large-nu check")
    def test_matern_torch_large_nu_quadrature_matches_reference(self):
        import torch

        q = torch.tensor([1.0e-4, 1.0e-2, 0.1, 1.0, 10.0], dtype=torch.float64)
        references = {
            50.0: [
                0.9999489809204696,
                0.9949112222225329,
                0.9502850071155715,
                0.6019800393501029,
                0.007722614684227558,
            ],
            100.0: [
                0.9999494962378670,
                0.9949623567823882,
                0.9507614915233792,
                0.6042555686374476,
                0.007236608209520452,
            ],
            500.0: [
                0.9999499010571133,
                0.9950025342525368,
                0.9511365123501992,
                0.6060757316287829,
                0.006838742669688495,
            ],
            1000.0: [
                0.9999499512036878,
                0.9950075116501042,
                0.9511830102789509,
                0.6063032030052086,
                0.006788413018988450,
            ],
        }

        for nu_value, expected_values in references.items():
            with self.subTest(nu=nu_value):
                actual = gnp.matern_correlation_from_squared_distance(q, nu_value)
                expected = torch.tensor(expected_values, dtype=torch.float64)
                self.assertTrue(torch.all(torch.isfinite(actual)))
                self.assertTrue(
                    torch.allclose(actual, expected, rtol=5.0e-11, atol=5.0e-13)
                )
                self.assertTrue(torch.all((actual >= 0.0) & (actual <= 1.0)))
                self.assertTrue(torch.all(actual[1:] <= actual[:-1]))

    @unittest.skipUnless(_backend_name() == "torch", "Torch-only large-nu check")
    def test_matern_torch_uniform_large_nu_derivatives_match_reference(self):
        import torch

        references = {
            70.0: [
                (-0.5046423571580669, 1.0420406210415090e-6),
                (-0.3037629799450966, 4.6440505959878030e-5),
                (-0.003531324281075409, -9.935448269714440e-6),
            ],
            100.0: [
                (-0.5024803464516484, 5.062348121259406e-7),
                (-0.3036229798122823, 2.2755022948318996e-5),
                (-0.003483865841168112, -4.921622449103403e-6),
            ],
            500.0: [
                (-0.4984932487219688, 1.992933894832013e-8),
                (-0.3033402948814433, 9.099133394802585e-7),
                (-0.003392432874917330, -2.010474434418220e-7),
            ],
            1000.0: [
                (-0.4979992601114278, 4.972465239855861e-9),
                (-0.3033030253867767, 2.274642298228338e-7),
                (-0.003380733965687631, -5.039763711663118e-8),
            ],
        }

        for nu_value, expected_derivatives in references.items():
            for q_value, (expected_dq, expected_dnu) in zip(
                (0.01, 1.0, 10.0), expected_derivatives
            ):
                with self.subTest(nu=nu_value, q=q_value):
                    q = torch.tensor(q_value, dtype=torch.float64, requires_grad=True)
                    nu = torch.tensor(
                        nu_value, dtype=torch.float64, requires_grad=True
                    )
                    value = gnp.matern_correlation_from_squared_distance(q, nu)
                    actual_dq, actual_dnu = torch.autograd.grad(value, (q, nu))
                    self.assertTrue(torch.isfinite(value))
                    self.assertTrue(
                        torch.allclose(
                            actual_dq,
                            torch.tensor(expected_dq, dtype=torch.float64),
                            rtol=5.0e-11,
                            atol=1.0e-11,
                        )
                    )
                    self.assertTrue(
                        torch.allclose(
                            actual_dnu,
                            torch.tensor(expected_dnu, dtype=torch.float64),
                            rtol=5.0e-8,
                            atol=5.0e-14,
                        )
                    )

    @unittest.skipUnless(_backend_name() == "torch", "Torch-only large-nu check")
    def test_matern_torch_auto_switch_matches_quadrature(self):
        import torch

        for nu_value in (69.9, 70.0, 70.1):
            with self.subTest(nu=nu_value):
                q_auto = torch.tensor(
                    [1.0e-4, 0.01, 0.1, 1.0, 10.0],
                    dtype=torch.float64,
                    requires_grad=True,
                )
                nu_auto = torch.tensor(
                    nu_value, dtype=torch.float64, requires_grad=True
                )
                value_auto = gnp.matern_correlation_from_squared_distance(
                    q_auto, nu_auto
                )
                grad_auto = torch.autograd.grad(
                    value_auto.sum(), (q_auto, nu_auto)
                )

                q_reference = q_auto.detach().clone().requires_grad_(True)
                nu_reference = nu_auto.detach().clone().requires_grad_(True)
                value_reference = gnp.matern_correlation_from_squared_distance(
                    q_reference,
                    nu_reference,
                    large_nu_method="quadrature",
                )
                grad_reference = torch.autograd.grad(
                    value_reference.sum(), (q_reference, nu_reference)
                )

                self.assertTrue(
                    torch.allclose(
                        value_auto,
                        value_reference,
                        rtol=5.0e-11,
                        atol=5.0e-13,
                    )
                )
                self.assertTrue(
                    torch.allclose(
                        grad_auto[0],
                        grad_reference[0],
                        rtol=5.0e-10,
                        atol=1.0e-11,
                    )
                )
                self.assertTrue(
                    torch.allclose(
                        grad_auto[1],
                        grad_reference[1],
                        rtol=5.0e-8,
                        atol=5.0e-13,
                    )
                )

    @unittest.skipUnless(_backend_name() == "torch", "Torch-only method check")
    def test_matern_torch_explicit_uniform_requires_eligible_nu(self):
        import torch

        q = torch.tensor([0.1, 1.0], dtype=torch.float64)
        with self.assertRaisesRegex(ValueError, "requires scalar nu >= 70"):
            gnp.matern_correlation_from_squared_distance(
                q,
                69.9,
                large_nu_method="uniform_asymptotic",
            )
        with self.assertRaisesRegex(ValueError, "requires scalar nu >= 70"):
            gnp.matern_correlation_from_squared_distance(
                q,
                torch.tensor([70.0, 71.0], dtype=torch.float64),
                large_nu_method="uniform_asymptotic",
            )

    @unittest.skipUnless(_backend_name() == "torch", "Torch-only method check")
    def test_matern_torch_quadrature_bypasses_fixed_half_integer_path(self):
        from unittest import mock

        import gpmp.num.matern_torch as matern_torch

        q = gnp.asarray([0.1, 1.0])
        quadrature = matern_torch._scalar_nu_log_besselke_quadrature
        with mock.patch.object(
            matern_torch,
            "_scalar_nu_log_besselke_quadrature",
            wraps=quadrature,
        ) as quadrature_mock:
            gnp.matern_correlation_from_squared_distance(
                q,
                1.5,
                large_nu_method="quadrature",
            )
        quadrature_mock.assert_called_once()

    def test_matern_rejects_removed_interpolation_method(self):
        with self.assertRaisesRegex(ValueError, "large_nu_method"):
            gnp.matern_correlation_from_squared_distance(
                gnp.asarray([0.1, 1.0]),
                20.3,
                large_nu_method="half_integer_interp",
            )

    @unittest.skipUnless(_backend_name() == "torch", "Torch-only large-nu check")
    def test_matern_torch_uniform_large_nu_is_psd_to_roundoff(self):
        import torch

        generator = torch.Generator().manual_seed(7132)
        for dimension in (1, 2, 5):
            x = torch.randn(
                (24, dimension), dtype=torch.float64, generator=generator
            )
            x = torch.cat((x, x[:2] + 1.0e-9), dim=0)
            q = (x[:, None, :] - x[None, :, :]).square().sum(dim=2)
            for nu_value in (70.0, 70.1, 100.0, 500.0):
                with self.subTest(dimension=dimension, nu=nu_value):
                    correlation = gnp.matern_correlation_from_squared_distance(
                        q, nu_value
                    )
                    reference = gnp.matern_correlation_from_squared_distance(
                        q,
                        nu_value,
                        large_nu_method="quadrature",
                    )
                    eigenvalues = torch.linalg.eigvalsh(
                        0.5 * (correlation + correlation.T)
                    )
                    self.assertTrue(torch.all(torch.isfinite(correlation)))
                    self.assertTrue(
                        torch.allclose(
                            correlation,
                            reference,
                            rtol=5.0e-10,
                            atol=5.0e-12,
                        )
                    )
                    self.assertGreaterEqual(float(eigenvalues[0]), -1.0e-9)

    @unittest.skipUnless(_backend_name() == "torch", "Torch-only likelihood check")
    def test_matern_torch_auto_likelihood_gradient_matches_quadrature(self):
        import torch

        x = torch.tensor(
            [
                [0.02, 0.11],
                [0.18, 0.83],
                [0.37, 0.46],
                [0.61, 0.07],
                [0.79, 0.68],
                [0.96, 0.29],
            ],
            dtype=torch.float64,
        )
        z = torch.tensor([0.2, -0.5, 0.7, -0.1, 0.9, 0.3], dtype=torch.float64)

        def covariance_reference(x_, y_, param_, pairwise=False):
            return kernel.matern_covariance(
                x_,
                y_,
                param_,
                pairwise=pairwise,
                large_nu_method="quadrature",
            )

        model_auto = gp.Model(
            _constant_mean, kernel.matern_covariance, meantype="linear_predictor"
        )
        model_reference = gp.Model(
            _constant_mean, covariance_reference, meantype="linear_predictor"
        )

        for nu_value in (69.9, 70.0, 70.1):
            with self.subTest(nu=nu_value):
                base = torch.tensor(
                    [math.log(1.2), math.log(nu_value), 1.1, 0.9],
                    dtype=torch.float64,
                )
                param_auto = base.clone().requires_grad_(True)
                value_auto = kernel.negative_log_restricted_likelihood(
                    model_auto, param_auto, x, z
                )
                grad_auto = torch.autograd.grad(value_auto, param_auto)[0]

                param_reference = base.clone().requires_grad_(True)
                value_reference = kernel.negative_log_restricted_likelihood(
                    model_reference, param_reference, x, z
                )
                grad_reference = torch.autograd.grad(
                    value_reference, param_reference
                )[0]

                self.assertTrue(
                    torch.allclose(
                        value_auto,
                        value_reference,
                        rtol=2.0e-9,
                        atol=2.0e-10,
                    )
                )
                self.assertTrue(
                    torch.allclose(
                        grad_auto,
                        grad_reference,
                        rtol=2.0e-7,
                        atol=2.0e-9,
                    )
                )

    @unittest.skipUnless(_backend_name() == "torch", "Torch-only PSD policy check")
    def test_matern_torch_quadrature_path_is_psd_to_roundoff(self):
        import torch

        x = torch.cat(
            (
                torch.linspace(0.0, 2.0, 24, dtype=torch.float64),
                torch.tensor([1.0e-10, 1.0 + 1.0e-10], dtype=torch.float64),
            )
        )
        q = (x[:, None] - x[None, :]).square()
        for nu_value in (0.7, 1.0, 2.0, 10.0, 20.3, 40.0):
            with self.subTest(nu=nu_value):
                correlation = gnp.matern_correlation_from_squared_distance(q, nu_value)
                eigenvalues = torch.linalg.eigvalsh(
                    0.5 * (correlation + correlation.T)
                )
                self.assertGreaterEqual(float(eigenvalues[0]), -1.0e-10)



if __name__ == "__main__":
    unittest.main()
