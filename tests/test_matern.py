import math
import unittest
from types import SimpleNamespace

import numpy as np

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

    def test_matern_large_nu_interpolation_matches_quadrature(self):
        q = gnp.asarray(np.linspace(0.0, 8.0, 20))
        quad = gnp.matern_correlation_from_squared_distance(
            q, 20.3, large_nu_method="quadrature"
        )
        interp = gnp.matern_correlation_from_squared_distance(
            q, 20.3, large_nu_method="half_integer_interp"
        )
        quad_np = _to_numpy(quad)
        interp_np = _to_numpy(interp)
        rel = np.linalg.norm(interp_np - quad_np) / np.linalg.norm(quad_np)
        self.assertLessEqual(rel, 1.0e-4)

    @unittest.skipUnless(_backend_name() == "numpy", "NumPy-only large-nu check")
    def test_matern_numpy_large_nu_interpolation_keeps_finite_values(self):
        q = gnp.asarray([0.0, 1.0, 10.0, 100.0])
        quad = gnp.matern_correlation_from_squared_distance(
            q, 50.0, large_nu_method="quadrature"
        )
        interp = gnp.matern_correlation_from_squared_distance(
            q, 50.0, large_nu_method="half_integer_interp"
        )
        gaussian = np.exp(-0.5 * _to_numpy(q))
        quad_np = _to_numpy(quad)
        interp_np = _to_numpy(interp)
        rel = np.linalg.norm(interp_np - quad_np) / np.linalg.norm(quad_np)

        self.assertTrue(np.all(np.isfinite(interp_np)))
        self.assertLessEqual(rel, 1.0e-4)
        self.assertGreater(abs(interp_np[2] - gaussian[2]), 5.0e-4)

    @unittest.skipUnless(_backend_name() == "numpy", "NumPy-only large-nu check")
    def test_matern_numpy_large_nu_repair_is_finite(self):
        q = gnp.asarray([0.0, 1.0e-8, 1.0e-4, 1.0e-2, 0.1, 1.0, 10.0, 100.0])
        for method in ("quadrature", "half_integer_interp"):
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
        k = kernel.matern_covariance(x, y, param_nu, nodes=192)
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
                kernel.matern_covariance(x, y, param_, nodes=192).sum().detach()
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

        k = kernel.matern_covariance(x, None, param, nodes=192)
        torch.diag(k).sum().backward()

        self.assertTrue(torch.allclose(loginvrho.grad, torch.zeros_like(loginvrho.grad)))
        self.assertTrue(
            torch.allclose(
                lognu.grad, torch.zeros_like(lognu.grad), atol=1e-12, rtol=0.0
            )
        )
        self.assertIsNotNone(log_sigma2.grad)

    @unittest.skipUnless(_backend_name() == "torch", "Torch-only interpolation gradient check")
    def test_matern_large_nu_interpolation_has_nu_gradient(self):
        import torch

        q = torch.linspace(0.0, 8.0, 20, dtype=torch.float64)
        nu = torch.tensor(20.3, dtype=torch.float64, requires_grad=True)
        k = gnp.matern_correlation_from_squared_distance(
            q, nu, large_nu_method="half_integer_interp"
        )
        k.sum().backward()
        self.assertTrue(torch.isfinite(nu.grad))


if __name__ == "__main__":
    unittest.main()
