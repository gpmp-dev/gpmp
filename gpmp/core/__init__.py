# gpmp/core/__init__.py
# --------------------------------------------------------------
# Author: Emmanuel Vazquez <emmanuel.vazquez@centralesupelec.fr>
# Copyright (c) 2022-2026, CentraleSupelec
# License: GPLv3 (see LICENSE)
# --------------------------------------------------------------

"""
Low-level exact GP / kriging computations.

The public entry point is :class:`gpmp.core.Model`. It stores mean and
covariance callables, keeps their parameter vectors explicit, and exposes
prediction, likelihood, leave-one-out, Fisher-information, and sample-path
computations.
"""

from .model import Model

__all__ = ["Model"]
