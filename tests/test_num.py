# tests/test_num.py
# --------------------------------------------------------------
# Author: Emmanuel Vazquez <emmanuel.vazquez@centralesupelec.fr>
# Copyright (c) 2022-2026, CentraleSupelec
# License: GPLv3 (see LICENSE)
# --------------------------------------------------------------
"""Tests for the backend-independent numerical API."""

import unittest

import gpmp.num as gnp


class TestRandomConstructors(unittest.TestCase):
    def test_rand_accepts_positional_and_tuple_shapes(self):
        gnp.set_seed(123)
        positional = gnp.rand(2, 3)
        gnp.set_seed(123)
        tuple_shape = gnp.rand((2, 3))

        self.assertEqual(tuple(positional.shape), (2, 3))
        self.assertEqual(tuple(tuple_shape.shape), (2, 3))
        self.assertTrue(gnp.allclose(positional, tuple_shape))

    def test_randn_accepts_positional_and_tuple_shapes(self):
        gnp.set_seed(123)
        positional = gnp.randn(2, 3)
        gnp.set_seed(123)
        tuple_shape = gnp.randn((2, 3))

        self.assertEqual(tuple(positional.shape), (2, 3))
        self.assertEqual(tuple(tuple_shape.shape), (2, 3))
        self.assertTrue(gnp.allclose(positional, tuple_shape))

    def test_random_constructors_without_shape_return_scalars(self):
        self.assertEqual(tuple(gnp.rand().shape), ())
        self.assertEqual(tuple(gnp.randn().shape), ())


if __name__ == "__main__":
    unittest.main()
