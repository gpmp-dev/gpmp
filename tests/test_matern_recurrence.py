import math
import unittest
from unittest import mock

import gpmp as gp
import gpmp.kernel as kernel
import gpmp.num as gnp
from gpmp.config import get_config


TORCH_BACKEND = type(gnp.asarray([0.0])).__module__.split(".")[0] == "torch"
if TORCH_BACKEND:
    import torch

    import gpmp.num.matern_torch as matern_torch

    recurrence_or_fallback = (
        matern_torch._matern_correlation_from_squared_distance_recurrence_or_fallback
    )
    recurrence_function = (
        matern_torch.matern_correlation_from_squared_distance_recurrence
    )
    value_recurrence_function = (
        matern_torch.matern_correlation_from_squared_distance_recurrence_value
    )
else:
    torch = None
    matern_torch = None
    recurrence_or_fallback = None
    recurrence_function = None
    value_recurrence_function = None


@unittest.skipUnless(TORCH_BACKEND, "Torch-only Matérn recurrence checks")
class TestMaternRecurrence(unittest.TestCase):
    def setUp(self):
        dispatch = get_config().matern_torch_dispatch
        self.dispatch = dispatch
        self.dispatch_snapshot = {
            "mode": dispatch.mode,
            "calibrated_num_threads": dispatch.calibrated_num_threads,
            "global_value_min_numel": dispatch.global_value_min_numel,
            "global_gradient_min_numel": dispatch.global_gradient_min_numel,
            "nu_bucket_upper_bounds": dispatch.nu_bucket_upper_bounds,
            "bucket_value_min_numel": dispatch.bucket_value_min_numel,
            "bucket_gradient_min_numel": dispatch.bucket_gradient_min_numel,
        }

    def tearDown(self):
        snapshot = self.dispatch_snapshot
        self.dispatch.update_profiles(
            calibrated_num_threads=snapshot["calibrated_num_threads"],
            global_value_min_numel=snapshot["global_value_min_numel"],
            global_gradient_min_numel=snapshot["global_gradient_min_numel"],
            nu_bucket_upper_bounds=snapshot["nu_bucket_upper_bounds"],
            bucket_value_min_numel=snapshot["bucket_value_min_numel"],
            bucket_gradient_min_numel=snapshot["bucket_gradient_min_numel"],
        )
        self.dispatch.mode = snapshot["mode"]

    def _set_all_thresholds(self, threshold):
        n_buckets = len(self.dispatch.nu_bucket_upper_bounds)
        self.dispatch.update_profiles(
            calibrated_num_threads=torch.get_num_threads(),
            global_value_min_numel=threshold,
            global_gradient_min_numel=threshold,
            nu_bucket_upper_bounds=self.dispatch.nu_bucket_upper_bounds,
            bucket_value_min_numel=(threshold,) * n_buckets,
            bucket_gradient_min_numel=(threshold,) * n_buckets,
        )

    def test_recurrence_is_not_part_of_public_num_api(self):
        self.assertFalse(
            hasattr(
                gnp,
                "matern_correlation_from_squared_distance_recurrence",
            )
        )
        self.assertFalse(
            hasattr(
                gnp,
                "_matern_correlation_from_squared_distance_recurrence_or_fallback",
            )
        )
        self.assertFalse(hasattr(gnp, "calibrate_matern_dispatch"))

    def test_public_path_uses_recurrence_for_eligible_inputs(self):
        self._set_all_thresholds(1)
        q = torch.tensor([0.1, 1.0], dtype=torch.float64, requires_grad=True)
        nu = torch.tensor(1.37, dtype=torch.float64, requires_grad=True)
        with mock.patch.object(
            matern_torch,
            "matern_correlation_from_squared_distance_recurrence",
            wraps=recurrence_function,
        ) as recurrence:
            value = matern_torch.matern_correlation_from_squared_distance(q, nu)
            value.sum().backward()
        recurrence.assert_called_once()

    def test_public_path_uses_value_recurrence_without_gradients(self):
        self._set_all_thresholds(1)
        q = torch.tensor([0.0, 0.1, 1.0], dtype=torch.float64)
        for nu_value in (0.35, 1.37):
            with self.subTest(nu=nu_value):
                nu = torch.tensor(nu_value, dtype=torch.float64)
                with mock.patch.object(
                    matern_torch,
                    "matern_correlation_from_squared_distance_recurrence_value",
                    wraps=value_recurrence_function,
                ) as recurrence:
                    value = matern_torch.matern_correlation_from_squared_distance(
                        q, nu
                    )
                recurrence.assert_called_once()
                self.assertFalse(value.requires_grad)

    def test_global_dispatch_respects_value_and_gradient_thresholds(self):
        self.dispatch.update_profiles(
            calibrated_num_threads=torch.get_num_threads(),
            global_value_min_numel=4,
            global_gradient_min_numel=5,
            nu_bucket_upper_bounds=self.dispatch.nu_bucket_upper_bounds,
            bucket_value_min_numel=self.dispatch.bucket_value_min_numel,
            bucket_gradient_min_numel=self.dispatch.bucket_gradient_min_numel,
        )
        for size, requires_grad, expected_calls in (
            (3, False, 0),
            (4, False, 1),
            (4, True, 0),
            (5, True, 1),
        ):
            with self.subTest(size=size, requires_grad=requires_grad):
                q = torch.linspace(0.1, 1.0, size, dtype=torch.float64)
                q.requires_grad_(requires_grad)
                nu = torch.tensor(
                    1.37, dtype=torch.float64, requires_grad=requires_grad
                )
                function_name = (
                    "matern_correlation_from_squared_distance_recurrence"
                    if requires_grad
                    else "matern_correlation_from_squared_distance_recurrence_value"
                )
                wrapped = (
                    recurrence_function
                    if requires_grad
                    else value_recurrence_function
                )
                with mock.patch.object(
                    matern_torch, function_name, wraps=wrapped
                ) as recurrence:
                    matern_torch.matern_correlation_from_squared_distance(q, nu)
                self.assertEqual(recurrence.call_count, expected_calls)

    def test_nu_bucket_dispatch_uses_configured_thresholds(self):
        self.dispatch.update_profiles(
            calibrated_num_threads=torch.get_num_threads(),
            global_value_min_numel=20,
            global_gradient_min_numel=20,
            nu_bucket_upper_bounds=(2.0, 10.0, 30.0, 50.0, 70.0),
            bucket_value_min_numel=(10, 9, 8, 4, 3),
            bucket_gradient_min_numel=(11, 10, 9, 6, 3),
        )
        self.dispatch.mode = "nu_buckets"
        self.assertEqual(matern_torch._recurrence_min_numel(1.37, False), 10)
        self.assertEqual(matern_torch._recurrence_min_numel(40.0, False), 4)
        self.assertEqual(matern_torch._recurrence_min_numel(60.0, True), 3)

        q = torch.linspace(0.1, 1.0, 4, dtype=torch.float64)
        for nu_value, expected_calls in ((20.3, 0), (40.0, 1)):
            with self.subTest(nu=nu_value):
                with mock.patch.object(
                    matern_torch,
                    "matern_correlation_from_squared_distance_recurrence_value",
                    wraps=value_recurrence_function,
                ) as recurrence:
                    matern_torch.matern_correlation_from_squared_distance(
                        q, nu_value
                    )
                self.assertEqual(recurrence.call_count, expected_calls)

    def test_thread_count_mismatch_disables_calibrated_profile(self):
        n_buckets = len(self.dispatch.nu_bucket_upper_bounds)
        self.dispatch.update_profiles(
            calibrated_num_threads=torch.get_num_threads() + 1,
            global_value_min_numel=1,
            global_gradient_min_numel=1,
            nu_bucket_upper_bounds=self.dispatch.nu_bucket_upper_bounds,
            bucket_value_min_numel=(1,) * n_buckets,
            bucket_gradient_min_numel=(1,) * n_buckets,
        )
        self.assertIsNone(matern_torch._recurrence_min_numel(1.37, False))

        q = torch.tensor([0.1, 1.0], dtype=torch.float64)
        with mock.patch.object(
            matern_torch,
            "matern_correlation_from_squared_distance_recurrence_value",
            wraps=value_recurrence_function,
        ) as recurrence:
            matern_torch.matern_correlation_from_squared_distance(q, 1.37)
        recurrence.assert_not_called()

    def test_none_threshold_disables_recurrence(self):
        n_buckets = len(self.dispatch.nu_bucket_upper_bounds)
        self.dispatch.update_profiles(
            calibrated_num_threads=torch.get_num_threads(),
            global_value_min_numel=None,
            global_gradient_min_numel=None,
            nu_bucket_upper_bounds=self.dispatch.nu_bucket_upper_bounds,
            bucket_value_min_numel=(None,) * n_buckets,
            bucket_gradient_min_numel=(None,) * n_buckets,
        )
        q = torch.tensor([0.1, 1.0], dtype=torch.float64)
        with mock.patch.object(
            matern_torch,
            "matern_correlation_from_squared_distance_recurrence_value",
            wraps=value_recurrence_function,
        ) as recurrence:
            matern_torch.matern_correlation_from_squared_distance(q, 1.37)
        recurrence.assert_not_called()

    def test_dispatch_configuration_rejects_invalid_mode(self):
        with self.assertRaisesRegex(ValueError, "global.*nu_buckets"):
            self.dispatch.mode = "invalid"

    def test_stable_dispatch_threshold_requires_margin_at_larger_sizes(self):
        threshold = matern_torch._stable_dispatch_threshold(
            (128, 256, 512, 1024),
            (0.8, 1.3, 1.1, 1.4),
            1.2,
        )
        self.assertEqual(threshold, 1024)
        self.assertIsNone(
            matern_torch._stable_dispatch_threshold(
                (128, 256), (0.8, 1.1), 1.2
            )
        )

    def test_calibrated_profiles_include_global_and_bucket_thresholds(self):
        rows = []
        nu_values = (1.0, 5.0, 20.0, 40.0, 60.0)
        for path in ("value", "gradient"):
            for bucket_index, nu_value in enumerate(nu_values):
                first_speedup = 1.1 if path == "value" and bucket_index == 0 else 1.3
                rows.extend(
                    (
                        {
                            "path": path,
                            "size": 4,
                            "nu": nu_value,
                            "speedup": first_speedup,
                        },
                        {
                            "path": path,
                            "size": 8,
                            "nu": nu_value,
                            "speedup": 2.0,
                        },
                    )
                )
        profiles = matern_torch._calibrated_dispatch_profiles(
            rows,
            (4, 8),
            (2.0, 10.0, 30.0, 50.0, 70.0),
            1.2,
        )
        self.assertEqual(profiles["value"]["global_min_numel"], 8)
        self.assertEqual(
            profiles["value"]["bucket_min_numel"], (8, 4, 4, 4, 4)
        )
        self.assertEqual(profiles["gradient"]["global_min_numel"], 4)
        self.assertEqual(
            profiles["gradient"]["bucket_min_numel"], (4, 4, 4, 4, 4)
        )

    def test_calibration_updates_both_profiles_atomically(self):
        profiles = {
            "value": {
                "global_min_numel": 16,
                "bucket_min_numel": (16, 16, 8, 8, 4),
            },
            "gradient": {
                "global_min_numel": 32,
                "bucket_min_numel": (32, 16, 16, 8, 8),
            },
        }

        def fake_value(q, _nu, _method):
            return torch.ones_like(q)

        def fake_gradient(q, _nu, _method):
            return torch.ones_like(q), torch.ones_like(q), torch.ones(())

        with mock.patch.object(
            matern_torch, "_calibration_value", side_effect=fake_value
        ), mock.patch.object(
            matern_torch, "_calibration_gradient", side_effect=fake_gradient
        ), mock.patch.object(
            matern_torch,
            "_paired_median_elapsed",
            return_value=(1.0, 1.0, 1.0),
        ), mock.patch.object(
            matern_torch,
            "_calibrated_dispatch_profiles",
            return_value=profiles,
        ):
            result = matern_torch.calibrate_matern_dispatch(
                sizes=(2,), warmup=0, repeat=1
            )

        self.assertEqual(self.dispatch.global_value_min_numel, 16)
        self.assertEqual(self.dispatch.global_gradient_min_numel, 32)
        self.assertEqual(
            self.dispatch.bucket_value_min_numel, (16, 16, 8, 8, 4)
        )
        self.assertEqual(result["profiles"], profiles)
        self.assertEqual(result["configuration"]["active_mode"], "global")

    def test_value_recurrence_matches_quadrature(self):
        q = torch.tensor(
            [0.0, 1.0e-12, 1.0e-6, 0.1, 1.0, 10.0, 100.0],
            dtype=torch.float64,
        )
        for nu_value in (
            0.05,
            0.35,
            0.5 + 1.0e-8,
            1.37,
            1.5 - 1.0e-8,
            3.5,
            5.0,
            20.3,
            40.0,
            69.9,
        ):
            with self.subTest(nu=nu_value):
                nu = torch.tensor(nu_value, dtype=torch.float64)
                actual = value_recurrence_function(q, nu)
                reference = matern_torch.matern_correlation_from_squared_distance(
                    q,
                    nu,
                    large_nu_method="quadrature",
                )
                self.assertTrue(
                    torch.allclose(actual, reference, rtol=1.0e-10, atol=5.0e-12)
                )

    def test_value_recurrence_covariance_is_psd_to_roundoff(self):
        generator = torch.Generator().manual_seed(7132)
        x = torch.randn((24, 2), dtype=torch.float64, generator=generator)
        x = torch.cat((x, x[:2] + 1.0e-9), dim=0)
        q = (x[:, None, :] - x[None, :, :]).square().sum(dim=2)
        for nu_value in (0.35, 1.37, 3.5, 20.3, 69.9):
            with self.subTest(nu=nu_value):
                correlation = value_recurrence_function(
                    q, torch.tensor(nu_value, dtype=torch.float64)
                )
                eigenvalues = torch.linalg.eigvalsh(
                    0.5 * (correlation + correlation.T)
                )
                self.assertGreaterEqual(float(eigenvalues[0]), -1.0e-10)

    def test_fixed_half_integer_without_gradients_keeps_closed_form(self):
        q = torch.tensor([0.0, 0.1, 1.0], dtype=torch.float64)
        nu = torch.tensor(1.5, dtype=torch.float64)
        with mock.patch.object(
            matern_torch,
            "matern_correlation_from_squared_distance_recurrence_value",
            wraps=value_recurrence_function,
        ) as recurrence:
            matern_torch.matern_correlation_from_squared_distance(q, nu)
        recurrence.assert_not_called()

    def test_recurrence_matches_quadrature_values_and_gradients(self):
        q_values = torch.tensor(
            [0.0, 1.0e-6, 1.0e-4, 0.1, 1.0, 10.0, 100.0],
            dtype=torch.float64,
        )
        for nu_value in (0.35, 0.5, 1.37, 1.5, 2.5, 5.0, 20.3, 40.0, 69.9):
            with self.subTest(nu=nu_value):
                q = q_values.clone().requires_grad_(True)
                nu = torch.tensor(
                    nu_value, dtype=torch.float64, requires_grad=True
                )
                actual = recurrence_function(q, nu)
                actual_grad = torch.autograd.grad(actual.sum(), (q, nu))

                q_reference = q_values.clone().requires_grad_(True)
                nu_reference = torch.tensor(
                    nu_value, dtype=torch.float64, requires_grad=True
                )
                reference = matern_torch.matern_correlation_from_squared_distance(
                    q_reference,
                    nu_reference,
                    large_nu_method="quadrature",
                )
                reference_grad = torch.autograd.grad(
                    reference.sum(), (q_reference, nu_reference)
                )

                self.assertTrue(
                    torch.allclose(actual, reference, rtol=1.0e-10, atol=5.0e-12)
                )
                self.assertTrue(
                    torch.allclose(
                        actual_grad[0],
                        reference_grad[0],
                        rtol=1.0e-9,
                        atol=5.0e-9,
                    )
                )
                self.assertTrue(
                    torch.allclose(
                        actual_grad[1],
                        reference_grad[1],
                        rtol=1.0e-8,
                        atol=5.0e-12,
                    )
                )

    def test_recurrence_gradcheck_at_regional_boundaries(self):
        for nu_value in (0.5, 1.5, 2.5, 1.37):
            z = torch.tensor([0.3, 2.0, 17.0, 25.0], dtype=torch.float64)
            q = (z.square() / (2.0 * nu_value)).requires_grad_(True)
            nu = torch.tensor(
                nu_value, dtype=torch.float64, requires_grad=True
            )
            with self.subTest(nu=nu_value):
                self.assertTrue(
                    torch.autograd.gradcheck(
                        recurrence_function,
                        (q, nu),
                        eps=1.0e-6,
                        atol=2.0e-6,
                        rtol=2.0e-5,
                    )
                )

    def test_higher_derivatives_use_autograd_quadrature(self):
        q = torch.tensor([0.1, 0.8], dtype=torch.float64, requires_grad=True)
        nu = torch.tensor(1.37, dtype=torch.float64, requires_grad=True)
        with mock.patch.object(
            matern_torch,
            "matern_correlation_from_squared_distance_recurrence",
            wraps=recurrence_function,
        ) as recurrence:
            self.assertTrue(
                torch.autograd.gradgradcheck(
                    lambda q_, nu_: recurrence_or_fallback(
                        q_, nu_, derivative_order=2
                    ),
                    (q, nu),
                    eps=1.0e-5,
                    atol=2.0e-5,
                    rtol=2.0e-4,
                )
            )
        recurrence.assert_not_called()

    def test_dispatcher_keeps_unsupported_cases_on_existing_path(self):
        fallback_cases = (
            (
                torch.tensor([0.1, 1.0], dtype=torch.float32, requires_grad=True),
                torch.tensor(1.37, dtype=torch.float32, requires_grad=True),
                {},
            ),
            (
                torch.tensor([0.1, 1.0], dtype=torch.float64, requires_grad=True),
                torch.tensor([1.2, 1.7], dtype=torch.float64, requires_grad=True),
                {},
            ),
            (
                torch.tensor([0.1, 1.0], dtype=torch.float64, requires_grad=True),
                torch.tensor(70.0, dtype=torch.float64, requires_grad=True),
                {},
            ),
            (
                torch.tensor([0.1, 1.0], dtype=torch.float64, requires_grad=True),
                torch.tensor(
                    0.5 + 5.0e-8, dtype=torch.float64, requires_grad=True
                ),
                {},
            ),
            (
                torch.tensor([0.1, 1.0], dtype=torch.float64, requires_grad=True),
                torch.tensor(0.35, dtype=torch.float64, requires_grad=True),
                {},
            ),
            (
                torch.tensor([0.1, 1.0], dtype=torch.float64, requires_grad=True),
                torch.tensor(1.5, dtype=torch.float64),
                {},
            ),
            (
                torch.tensor([0.1, 1.0], dtype=torch.float64, requires_grad=True),
                torch.tensor(1.37, dtype=torch.float64, requires_grad=True),
                {"large_nu_method": "quadrature"},
            ),
        )

        for q, nu, kwargs in fallback_cases:
            with self.subTest(dtype=q.dtype, nu=nu.detach(), kwargs=kwargs):
                with mock.patch.object(
                    matern_torch,
                    "matern_correlation_from_squared_distance_recurrence",
                    wraps=recurrence_function,
                ) as derivative_recurrence:
                    with mock.patch.object(
                        matern_torch,
                        "matern_correlation_from_squared_distance_recurrence_value",
                        wraps=value_recurrence_function,
                    ) as value_recurrence:
                        matern_torch.matern_correlation_from_squared_distance(
                            q, nu, **kwargs
                        )
                derivative_recurrence.assert_not_called()
                value_recurrence.assert_not_called()

    def test_exact_half_integer_uses_recurrence(self):
        self._set_all_thresholds(1)
        q = torch.tensor([0.1, 1.0], dtype=torch.float64, requires_grad=True)
        nu = torch.tensor(1.5, dtype=torch.float64, requires_grad=True)
        with mock.patch.object(
            matern_torch,
            "matern_correlation_from_squared_distance_recurrence",
            wraps=recurrence_function,
        ) as recurrence:
            matern_torch.matern_correlation_from_squared_distance(
                q, nu
            ).sum().backward()
        recurrence.assert_called_once()

    def test_recurrence_covariance_is_psd_to_roundoff(self):
        generator = torch.Generator().manual_seed(7132)
        for dimension in (1, 2, 5):
            x = torch.randn(
                (24, dimension), dtype=torch.float64, generator=generator
            )
            x = torch.cat((x, x[:2] + 1.0e-9), dim=0)
            q = (x[:, None, :] - x[None, :, :]).square().sum(dim=2)
            for nu_value in (0.7, 1.37, 2.5, 10.0, 20.3, 40.0):
                with self.subTest(dimension=dimension, nu=nu_value):
                    q_ = q.clone().requires_grad_(True)
                    nu = torch.tensor(
                        nu_value, dtype=torch.float64, requires_grad=True
                    )
                    correlation = recurrence_function(q_, nu)
                    eigenvalues = torch.linalg.eigvalsh(
                        0.5 * (correlation + correlation.T)
                    )
                    self.assertGreaterEqual(
                        float(eigenvalues[0].detach()), -1.0e-10
                    )

    def test_recurrence_likelihood_and_reml_match_quadrature(self):
        self._set_all_thresholds(1)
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

        def mean(_x, _param):
            return torch.ones((_x.shape[0], 1), dtype=_x.dtype, device=_x.device)

        def covariance_reference(x_, y_, param_, pairwise=False):
            return kernel.matern_covariance(
                x_,
                y_,
                param_,
                pairwise=pairwise,
                large_nu_method="quadrature",
            )

        model_auto = gp.Model(
            mean, kernel.matern_covariance, meantype="linear_predictor"
        )
        model_reference = gp.Model(
            mean, covariance_reference, meantype="linear_predictor"
        )
        base = torch.tensor(
            [math.log(1.2), math.log(20.3), 1.1, 0.9], dtype=torch.float64
        )

        for criterion in (
            kernel.negative_log_likelihood_zero_mean,
            kernel.negative_log_restricted_likelihood,
        ):
            with self.subTest(criterion=criterion.__name__):
                param = base.clone().requires_grad_(True)
                actual = criterion(model_auto, param, x, z)
                actual_grad = torch.autograd.grad(actual, param)[0]

                param_reference = base.clone().requires_grad_(True)
                reference = criterion(model_reference, param_reference, x, z)
                reference_grad = torch.autograd.grad(
                    reference, param_reference
                )[0]

                self.assertTrue(
                    torch.allclose(
                        actual, reference, rtol=2.0e-10, atol=2.0e-10
                    )
                )
                self.assertTrue(
                    torch.allclose(
                        actual_grad,
                        reference_grad,
                        rtol=2.0e-7,
                        atol=2.0e-8,
                    )
                )


if __name__ == "__main__":
    unittest.main()
