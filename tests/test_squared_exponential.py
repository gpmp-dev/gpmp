import math
import unittest

import numpy as np

import gpmp.kernel as kernel
import gpmp.num as gnp


def _to_numpy(x):
    if hasattr(x, "detach"):
        return x.detach().cpu().numpy()
    return np.asarray(x)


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
            [0.4, 0.2],
        ]
    )
    param = gnp.asarray([math.log(1.7), math.log(1.3), math.log(0.8)])
    return x, y, param


class TestSquaredExponentialCovariance(unittest.TestCase):
    def test_squared_exponential_kernel(self):
        h = gnp.asarray([0.0, 0.5, 1.2])
        actual = kernel.squared_exponential_kernel(h)
        expected = np.exp(-np.asarray(_to_numpy(h)) ** 2)
        self.assertTrue(np.allclose(_to_numpy(actual), expected))

    def test_squared_exponential_covariance_uses_scaled_squared_distance(self):
        x, y, param = _sample_inputs()
        sigma2 = gnp.exp(param[0])
        q = gnp.scaled_squared_distance(param[1:], x, y)
        expected = sigma2 * gnp.exp(-q)
        actual = kernel.squared_exponential_covariance(x, y, param)
        self.assertTrue(np.allclose(_to_numpy(actual), _to_numpy(expected)))

    def test_squared_exponential_covariance_pairwise(self):
        x, y, param = _sample_inputs()
        sigma2 = gnp.exp(param[0])
        q = gnp.scaled_squared_distance_elementwise(param[1:], x, y)
        expected = sigma2 * gnp.exp(-q)
        actual = kernel.squared_exponential_covariance(
            x, y, param, pairwise=True
        )
        self.assertEqual(actual.shape, (x.shape[0],))
        self.assertTrue(np.allclose(_to_numpy(actual), _to_numpy(expected)))

    def test_squared_exponential_covariance_self_pairwise(self):
        x, _, param = _sample_inputs()
        sigma2 = gnp.exp(param[0])
        actual = kernel.squared_exponential_covariance(
            x, None, param, pairwise=True
        )
        expected = sigma2 * gnp.ones((x.shape[0],))
        self.assertTrue(np.allclose(_to_numpy(actual), _to_numpy(expected)))


if __name__ == "__main__":
    unittest.main()
