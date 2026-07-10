# gpmp/num/matern_numpy.py
# --------------------------------------------------------------
# Author: Emmanuel Vazquez <emmanuel.vazquez@centralesupelec.fr>
# Copyright (c) 2022-2026, CentraleSupelec
# License: GPLv3 (see LICENSE)
# --------------------------------------------------------------
"""NumPy/SciPy Matérn correlation for continuous smoothness."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy import special

DEFAULT_QUADRATURE_NODES = 160
# Used only to repair non-finite Matérn evaluations.
GAUSSIAN_FALLBACK_NU_THRESHOLD = 50.0
# Large-order policies shared with the Torch API.
LARGE_NU_METHOD_AUTO = "auto"
LARGE_NU_METHOD_QUADRATURE = "quadrature"
LARGE_NU_METHOD_UNIFORM_ASYMPTOTIC = "uniform_asymptotic"
_LOG2 = math.log(2.0)


def _validate_large_nu_method(method: str) -> str:
    if method not in (
        LARGE_NU_METHOD_AUTO,
        LARGE_NU_METHOD_QUADRATURE,
        LARGE_NU_METHOD_UNIFORM_ASYMPTOTIC,
    ):
        raise ValueError(
            "large_nu_method must be 'auto', 'quadrature', "
            "or 'uniform_asymptotic'"
        )
    if method == LARGE_NU_METHOD_UNIFORM_ASYMPTOTIC:
        raise ValueError(
            "uniform_asymptotic is available only with the Torch backend"
        )
    return method


def _repair_nonfinite_with_gaussian_limit(
    rho: np.ndarray, q: np.ndarray, nu: Any
) -> np.ndarray:
    bad = ~np.isfinite(rho)
    if not np.any(bad):
        return rho

    gaussian_fallback = bad & (nu >= GAUSSIAN_FALLBACK_NU_THRESHOLD)
    if np.any(gaussian_fallback):
        rho = np.where(gaussian_fallback, np.exp(-0.5 * q), rho)

    if not np.all(np.isfinite(rho)):
        rho = np.nan_to_num(rho, nan=0.0, posinf=1.0, neginf=0.0)
    return rho


def _bessel_matern_from_broadcast(q: np.ndarray, nu: np.ndarray) -> np.ndarray:
    out = np.ones_like(q, dtype=np.float64)
    mask = q > 0.0
    if not np.any(mask):
        return out

    z = np.sqrt(2.0 * nu[mask] * q[mask])
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        log_rho = (
            (1.0 - nu[mask]) * _LOG2
            - special.gammaln(nu[mask])
            + nu[mask] * np.log(z)
            - z
            + np.log(special.kve(nu[mask], z))
        )
        rho = np.exp(log_rho)
    rho = _repair_nonfinite_with_gaussian_limit(rho, q[mask], nu[mask])
    out[mask] = rho
    return np.clip(out, 0.0, 1.0)


def matern_correlation_from_squared_distance(
    q: Any,
    nu: Any,
    *,
    nodes: int = DEFAULT_QUADRATURE_NODES,
    t_max: float = 20.0,
    large_nu_method: str = LARGE_NU_METHOD_AUTO,
) -> np.ndarray:
    """Evaluate the normalized Matérn correlation from squared distance.

    ``nodes`` and ``t_max`` are accepted for API compatibility with the Torch
    quadrature path. The NumPy backend uses SciPy's scaled Bessel function for
    ``"auto"`` and ``"quadrature"``. The explicit uniform expansion is
    available only with the Torch backend.
    """

    del nodes, t_max
    large_nu_method = _validate_large_nu_method(large_nu_method)
    q_arr = np.asarray(q, dtype=np.float64)
    nu_arr = np.asarray(nu, dtype=np.float64)

    if np.any(q_arr < 0.0):
        raise ValueError("q must be nonnegative")
    if np.any(nu_arr <= 0.0):
        raise ValueError("nu must be positive")

    q_b, nu_b = np.broadcast_arrays(q_arr, nu_arr)
    return _bessel_matern_from_broadcast(q_b, nu_b)


__all__ = [
    "DEFAULT_QUADRATURE_NODES",
    "LARGE_NU_METHOD_AUTO",
    "LARGE_NU_METHOD_QUADRATURE",
    "LARGE_NU_METHOD_UNIFORM_ASYMPTOTIC",
    "matern_correlation_from_squared_distance",
]
