"""
Unit tests for design-of-experiments utilities.
"""

import unittest

import numpy as np

import gpmp.misc.designs as designs
import gpmp.num as gnp
from gpmp.config import get_config


class TestDesigns(unittest.TestCase):

    def test_stochastic_designs_follow_global_seed(self):
        box = [[0.0, 0.0], [1.0, 1.0]]
        cases = [
            lambda: designs.randunif(2, 8, box),
            lambda: designs.ldrandunif(2, 8, box, max_iter=4),
            lambda: designs.maximinlhs(2, 8, box, max_iter=4),
            lambda: designs.maximinldlhs(2, 8, box),
        ]

        for make_design in cases:
            with self.subTest(make_design=make_design):
                gnp.set_seed(123)
                x1 = make_design()
                gnp.set_seed(123)
                x2 = make_design()
                self.assertTrue(np.allclose(x1, x2))

        self.assertEqual(get_config().seed, 123)


if __name__ == "__main__":
    unittest.main()
