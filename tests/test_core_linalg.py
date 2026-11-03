"""Regression checks for covariance solves, Fisher information and kriging."""

import unittest
from unittest.mock import patch

import numpy as np

import gpmp.core as core
import gpmp.num as gnp
from gpmp.core.kriging import _kriging_predictor_nullspace, kriging_predictor


def _mean(x, param):
    return gnp.hstack((gnp.ones((x.shape[0], 1)), x[:, :1]))


def _components(x, y, cpd=False):
    distance = gnp.abs(x[:, :1] - y[:, 0].reshape(1, -1))
    first = distance ** 3 if cpd else gnp.exp(-distance ** 2)
    return first, gnp.exp(-4.0 * distance ** 2)


def _covariance(cpd=False):
    def covariance(x, y, param, pairwise=False):
        if y is None:
            y = x
        first, second = _components(x, y, cpd)
        K = gnp.exp(param[0]) * first + gnp.exp(param[1]) * second
        if y is x:
            K = K + 0.1 * gnp.eye(x.shape[0])
        return gnp.diag(K) if pairwise else K

    return covariance


class TestCoreLinearAlgebra(unittest.TestCase):
    def setUp(self):
        self.x = gnp.asarray([[0.0], [0.15], [0.43], [0.9], [1.4], [1.8], [2.3]])
        self.xt = gnp.asarray([[-0.2], [0.3], [1.1], [2.5]])
        self.z = gnp.asarray([0.2, 0.7, -0.1, 1.2, 0.8, -0.5, 0.4])
        self.param = gnp.asarray([0.3, -0.4])

    def test_k_inverses_matches_direct_solves_and_preserves_shapes(self):
        model = core.Model(None, _covariance(), meantype="zero")
        K = gnp.to_np(model.covariance(self.x, self.x, self.param))
        for shape in ((len(self.x),), (len(self.x), 1)):
            with self.subTest(shape=shape):
                z = self.z.reshape(shape)
                norm2, Kinv1, Kinvz = model.k_inverses(self.x, z, self.param)
                z_np = gnp.to_np(z)
                expected_z = np.linalg.solve(K, z_np)
                expected_1 = np.linalg.solve(K, np.ones(shape))
                self.assertEqual(tuple(Kinv1.shape), shape)
                self.assertEqual(tuple(Kinvz.shape), shape)
                np.testing.assert_allclose(gnp.to_np(Kinv1), expected_1, rtol=1e-11, atol=1e-12)
                np.testing.assert_allclose(gnp.to_np(Kinvz), expected_z, rtol=1e-11, atol=1e-12)
                np.testing.assert_allclose(gnp.to_np(norm2), np.sum(z_np * expected_z, axis=0), rtol=1e-11)

    def test_fisher_matches_analytic_covariance_derivatives(self):
        for cpd in (False, True):
            with self.subTest(cpd=cpd):
                model = core.Model(_mean, _covariance(cpd), covparam=self.param)
                K = gnp.to_np(model.covariance(self.x, self.x, self.param))
                components = _components(self.x, self.x, cpd)
                derivatives = [np.exp(gnp.to_np(self.param)[i]) * gnp.to_np(A)
                               for i, A in enumerate(components)]
                if cpd:
                    P = gnp.to_np(_mean(self.x, None))
                    W = np.linalg.qr(P, mode="complete")[0][:, P.shape[1]:]
                    self.assertLess(np.linalg.eigvalsh(K)[0], 0.0)
                    K = W.T @ K @ W
                    derivatives = [W.T @ A @ W for A in derivatives]
                    actual = model.fisher_information_cpd(self.x)
                else:
                    actual = model.fisher_information(self.x)
                solved = [np.linalg.solve(K, A) for A in derivatives]
                expected = np.array([[0.5 * np.trace(A @ B) for B in solved] for A in solved])
                np.testing.assert_allclose(gnp.to_np(actual), expected, rtol=1e-8, atol=1e-10)

    def test_fisher_reports_non_positive_definite_covariance(self):
        K = gnp.diag(gnp.asarray([1.0, -1.0]))
        model = core.Model(None, lambda x, y, p: K, covparam=self.param, meantype="zero")
        with self.assertRaisesRegex(RuntimeError, "not positive definite"):
            model.fisher_information(self.x[:2])

    def test_fisher_does_not_mask_unrelated_factorization_errors(self):
        model = core.Model(None, _covariance(), covparam=self.param, meantype="zero")
        with patch.object(gnp, "cho_factor", side_effect=TypeError("invalid argument")):
            with self.assertRaisesRegex(TypeError, "invalid argument"):
                model.fisher_information(self.x)

    def _check_nullspace(self, cpd, q, force_fallback=False):
        mean = lambda x, param: _mean(x, param)[:, :q]
        model = core.Model(mean, _covariance(cpd), covparam=self.param)
        K = gnp.to_np(model.covariance(self.x, self.x, self.param))
        Kit = gnp.to_np(model.covariance(self.x, self.xt, self.param))
        Ktt = gnp.to_np(model.covariance(self.xt, None, self.param))
        P = gnp.to_np(mean(self.x, None))
        Pt = gnp.to_np(mean(self.xt, None))
        lhs = np.block([[K, P], [P.T, np.zeros((q, q))]])
        rhs = np.vstack((Kit, Pt.T))
        solution = np.linalg.solve(lhs, rhs)
        expected_covariance = Ktt - rhs.T @ solution
        if cpd:
            self.assertLess(np.linalg.eigvalsh(K)[0], 0.0)
        for return_type in (-1, 0, 1):
            with self.subTest(cpd=cpd, q=q, return_type=return_type):
                if force_fallback:
                    with patch.object(gnp, "solve", side_effect=RuntimeError("block solve failed")):
                        weights, variance = kriging_predictor(model, self.x, self.xt, return_type)
                else:
                    weights, variance = _kriging_predictor_nullspace(model, self.x, self.xt, return_type)
                weights_np = gnp.to_np(weights)
                np.testing.assert_allclose(weights_np, solution[:len(self.x)], rtol=1e-10, atol=1e-11)
                np.testing.assert_allclose(P.T @ weights_np, Pt.T, rtol=1e-11, atol=1e-11)
                if return_type == -1:
                    self.assertIsNone(variance)
                else:
                    expected = np.diag(expected_covariance) if return_type == 0 else expected_covariance
                    np.testing.assert_allclose(gnp.to_np(variance), expected, rtol=1e-10, atol=1e-11)

    def test_nullspace_matches_block_system_for_constant_and_linear_means(self):
        for q in (1, 2):
            self._check_nullspace(cpd=False, q=q)

    def test_nullspace_matches_block_system_for_cpd_kernel(self):
        self._check_nullspace(cpd=True, q=2)

    def test_block_solve_failure_uses_nullspace_predictor(self):
        self._check_nullspace(cpd=True, q=2, force_fallback=True)

    @unittest.skipUnless(gnp._gpmp_backend_ == "torch", "torch backend only")
    def test_k_inverses_preserves_autograd(self):
        import torch

        param = self.param.clone().requires_grad_(True)
        model = core.Model(None, _covariance(), meantype="zero")
        norm2, Kinv1, Kinvz = model.k_inverses(self.x, self.z, param)
        actual = torch.autograd.grad(norm2 + Kinv1.sum() + Kinvz.sum(), param)[0]
        K = model.covariance(self.x, self.x, param)
        expected_z = torch.linalg.solve(K, self.z)
        expected_1 = torch.linalg.solve(K, torch.ones_like(self.z))
        expected = torch.autograd.grad(self.z @ expected_z + expected_z.sum() + expected_1.sum(), param)[0]
        torch.testing.assert_close(actual, expected, rtol=1e-9, atol=1e-10)

    @unittest.skipUnless(gnp._gpmp_backend_ == "torch", "torch backend only")
    def test_fisher_preserves_autograd(self):
        import torch

        for cpd in (False, True):
            with self.subTest(cpd=cpd):
                param = self.param.clone().requires_grad_(True)
                model = core.Model(_mean, _covariance(cpd), covparam=param)
                method = model.fisher_information_cpd if cpd else model.fisher_information
                actual = torch.autograd.grad(method(self.x).sum(), param)[0]
                K = model.covariance(self.x, self.x, param)
                components = _components(self.x, self.x, cpd)
                derivatives = [param[i].exp() * A for i, A in enumerate(components)]
                if cpd:
                    P = _mean(self.x, None)
                    W = torch.linalg.qr(P, mode="complete")[0][:, P.shape[1]:]
                    K = W.T @ K @ W
                    derivatives = [W.T @ A @ W for A in derivatives]
                solved = [torch.linalg.solve(K, A) for A in derivatives]
                value = sum(0.5 * torch.trace(A @ B) for A in solved for B in solved)
                expected = torch.autograd.grad(value, param)[0]
                torch.testing.assert_close(actual, expected, rtol=1e-7, atol=1e-9)


if __name__ == "__main__":
    unittest.main()
