import unittest
import math

import gpmp.core as core
import gpmp.num as gnp


def _bad_covariance(x, y, covparam, pairwise=False):
    if pairwise:
        return gnp.zeros((x.shape[0],))
    return covparam[0] * gnp.zeros((x.shape[0], y.shape[0]))


class TestLikelihood(unittest.TestCase):
    def test_cholesky_failure_returns_scalar_for_nll(self):
        def crit(covparam, xi, zi):
            model = core.Model(None, _bad_covariance, meantype="zero")
            return model.negative_log_likelihood_zero_mean(covparam, xi, zi)

        xi = gnp.asarray([[0.0], [1.0]])
        zi = gnp.asarray([0.0, 1.0])
        covparam = gnp.asarray([1.0])
        value = crit(covparam, xi, zi)

        self.assertEqual(tuple(getattr(value, "shape", ())), ())
        self.assertTrue(math.isinf(gnp.to_scalar(value)))

    def test_cholesky_failure_returns_scalar_for_reml(self):
        def mean(x, meanparam):
            return gnp.ones((x.shape[0], 1))

        def crit(covparam, xi, zi):
            model = core.Model(mean, _bad_covariance, meantype="linear_predictor")
            model.meanparam = gnp.asarray([])
            return model.negative_log_restricted_likelihood(covparam, xi, zi)

        xi = gnp.asarray([[0.0], [1.0]])
        zi = gnp.asarray([0.0, 1.0])
        covparam = gnp.asarray([1.0])
        value = crit(covparam, xi, zi)

        self.assertEqual(tuple(getattr(value, "shape", ())), ())
        self.assertTrue(math.isinf(gnp.to_scalar(value)))

    def test_cholesky_failure_returns_connected_inf_for_nll(self):
        if getattr(gnp, "_gpmp_backend_", None) != "torch":
            self.skipTest("torch backend only")

        def crit(covparam, xi, zi):
            model = core.Model(None, _bad_covariance, meantype="zero")
            return model.negative_log_likelihood_zero_mean(covparam, xi, zi)

        xi = gnp.asarray([[0.0], [1.0]])
        zi = gnp.asarray([0.0, 1.0])
        covparam = gnp.asarray([1.0])
        wrapped = gnp.DifferentiableSelectionCriterion(crit, xi, zi)

        self.assertTrue(math.isinf(wrapped.evaluate_pre_grad(covparam)))
        self.assertTrue(
            gnp.allclose(wrapped.gradient(covparam), gnp.zeros_like(covparam))
        )

    def test_cholesky_failure_returns_connected_inf_for_reml(self):
        if getattr(gnp, "_gpmp_backend_", None) != "torch":
            self.skipTest("torch backend only")

        def mean(x, meanparam):
            return gnp.ones((x.shape[0], 1))

        def crit(covparam, xi, zi):
            model = core.Model(mean, _bad_covariance, meantype="linear_predictor")
            model.meanparam = gnp.asarray([])
            return model.negative_log_restricted_likelihood(covparam, xi, zi)

        xi = gnp.asarray([[0.0], [1.0]])
        zi = gnp.asarray([0.0, 1.0])
        covparam = gnp.asarray([1.0])
        wrapped = gnp.DifferentiableSelectionCriterion(crit, xi, zi)

        self.assertTrue(math.isinf(wrapped.evaluate_pre_grad(covparam)))
        self.assertTrue(
            gnp.allclose(wrapped.gradient(covparam), gnp.zeros_like(covparam))
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
