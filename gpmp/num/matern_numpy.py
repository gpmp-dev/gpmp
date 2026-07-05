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

DEFAULT_QUADRATURE_NODES = 192
REFERENCE_QUADRATURE_NODES = 512
LARGE_NU_INTERP_THRESHOLD = 20.0
LARGE_NU_METHOD_QUADRATURE = "quadrature"
LARGE_NU_METHOD_HALF_INTEGER_INTERP = "half_integer_interp"
_LOG2 = math.log(2.0)


def _validate_large_nu_method(method: str) -> str:
    if method not in (LARGE_NU_METHOD_QUADRATURE, LARGE_NU_METHOD_HALF_INTEGER_INTERP):
        raise ValueError(
            "large_nu_method must be 'quadrature' or 'half_integer_interp'"
        )
    return method


def _large_nu_interp_is_active(nu: np.ndarray, method: str) -> bool:
    if method != LARGE_NU_METHOD_HALF_INTEGER_INTERP:
        return False
    if nu.size != 1:
        return False
    return bool(float(nu.reshape(())) >= LARGE_NU_INTERP_THRESHOLD)


def _adjacent_half_integer_knots(nu: np.ndarray) -> tuple[float, float]:
    nu_value = float(nu.reshape(()))
    lower_p = math.floor(nu_value - 0.5)
    low = float(max(0, lower_p)) + 0.5
    high = float(max(0, lower_p + 1)) + 0.5
    return low, high


def _half_integer_squared_value(q: np.ndarray, nu_half: float) -> np.ndarray:
    p = int(round(float(nu_half) - 0.5))
    if p < 0:
        raise ValueError("half-integer knot must be positive")

    z = np.sqrt((2.0 * float(nu_half)) * q)
    poly = np.ones_like(q, dtype=np.float64)
    z_power = np.ones_like(q, dtype=np.float64)
    coeff = 1.0
    for j in range(1, p + 1):
        coeff *= 2.0 * (p - j + 1) / (j * (2 * p - j + 1))
        z_power = z_power * z
        poly = poly + coeff * z_power
    rho = np.exp(-z) * poly
    return np.where(q == 0.0, 1.0, rho)


def _large_nu_half_integer_interp(q: np.ndarray, nu: np.ndarray) -> np.ndarray:
    low, high = _adjacent_half_integer_knots(nu)
    width = high - low
    weight_high = (float(nu.reshape(())) - low) / width
    weight_low = 1.0 - weight_high
    rho_low = _half_integer_squared_value(q, low)
    rho_high = _half_integer_squared_value(q, high)
    rho = weight_low * rho_low + weight_high * rho_high
    return np.where(q == 0.0, 1.0, rho)


def matern_correlation_from_squared_distance(
    q: Any,
    nu: Any,
    *,
    nodes: int = DEFAULT_QUADRATURE_NODES,
    t_max: float = 20.0,
    large_nu_method: str = LARGE_NU_METHOD_QUADRATURE,
) -> np.ndarray:
    """Evaluate the normalized Matérn correlation from squared distance.

    ``nodes`` and ``t_max`` are accepted for API compatibility with the Torch
    quadrature path.  The NumPy backend uses SciPy's scaled Bessel function.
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
    if _large_nu_interp_is_active(nu_arr, large_nu_method):
        return _large_nu_half_integer_interp(q_b, nu_arr)

    out = np.ones_like(q_b, dtype=np.float64)
    mask = q_b > 0.0
    if not np.any(mask):
        return out

    z = np.sqrt(2.0 * nu_b[mask] * q_b[mask])
    log_rho = (
        (1.0 - nu_b[mask]) * _LOG2
        - special.gammaln(nu_b[mask])
        + nu_b[mask] * np.log(z)
        - z
        + np.log(special.kve(nu_b[mask], z))
    )
    out[mask] = np.exp(log_rho)
    return out


__all__ = [
    "DEFAULT_QUADRATURE_NODES",
    "REFERENCE_QUADRATURE_NODES",
    "LARGE_NU_METHOD_QUADRATURE",
    "LARGE_NU_METHOD_HALF_INTEGER_INTERP",
    "matern_correlation_from_squared_distance",
]
