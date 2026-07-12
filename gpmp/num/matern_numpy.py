# gpmp/num/matern_numpy.py
# --------------------------------------------------------------
# Author: Emmanuel Vazquez <emmanuel.vazquez@centralesupelec.fr>
# Copyright (c) 2022-2026, CentraleSupelec
# License: GPLv3 (see LICENSE)
# --------------------------------------------------------------
"""NumPy/SciPy Matérn correlation for continuous smoothness."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import special

from ._matern_common import (
    LARGE_NU_UNIFORM_THRESHOLD,
    LOG2 as _LOG2,
    LOG_PI_OVER_2 as _LOG_PI_OVER_2,
    UNIFORM_ASYMPTOTIC_COEFFICIENTS as _UNIFORM_ASYMPTOTIC_COEFFICIENTS,
)

DEFAULT_QUADRATURE_NODES = 160
# Used only to repair non-finite Matérn evaluations.
GAUSSIAN_FALLBACK_NU_THRESHOLD = 50.0
# Large-order policies shared with the Torch API.
LARGE_NU_METHOD_AUTO = "auto"
LARGE_NU_METHOD_QUADRATURE = "quadrature"
LARGE_NU_METHOD_UNIFORM_ASYMPTOTIC = "uniform_asymptotic"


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
    return method


def _use_uniform_asymptotic(nu: np.ndarray, method: str) -> bool:
    if method == LARGE_NU_METHOD_QUADRATURE:
        return False

    eligible = (
        nu.size == 1 and float(nu.reshape(())) >= LARGE_NU_UNIFORM_THRESHOLD
    )
    if method == LARGE_NU_METHOD_UNIFORM_ASYMPTOTIC and not eligible:
        raise ValueError(
            "uniform_asymptotic requires scalar nu >= "
            f"{LARGE_NU_UNIFORM_THRESHOLD:g}"
        )
    return eligible


def _large_nu_uniform_correlation(q: np.ndarray, nu: np.ndarray) -> np.ndarray:
    """Evaluate the Matérn correlation by a uniform large-order expansion."""

    q_b, _ = np.broadcast_arrays(q, nu)
    out_shape = q_b.shape
    q_flat = q_b.reshape(-1)
    nu0 = nu.reshape(())
    zero = q_flat == 0.0
    safe_q = np.where(zero, np.ones_like(q_flat), q_flat)
    z = np.sqrt(2.0 * nu0 * safe_q)

    u = z / nu0
    ra = np.sqrt(1.0 + u * u)
    gln = np.arcsinh(1.0 / u)
    h = 1.0 / (u + ra)
    arg = nu0 * (gln - h)

    v = 1.0 / ra
    v2 = v * v
    tau = -v / nu0

    series = np.ones_like(z)
    power = np.ones_like(z)
    coefficient_index = 0
    for degree in range(2, 12):
        polynomial = _UNIFORM_ASYMPTOTIC_COEFFICIENTS[coefficient_index]
        coefficient_index += 1
        for _ in range(2, degree + 1):
            polynomial = (
                polynomial * v2
                + _UNIFORM_ASYMPTOTIC_COEFFICIENTS[coefficient_index]
            )
            coefficient_index += 1
        power = power * tau
        series = series + power * polynomial

    if np.any(series <= 0.0):
        raise ValueError(
            "uniform large-order expansion produced a nonpositive series"
        )

    log_kve = (
        arg
        + np.log(series)
        + 0.5 * (_LOG_PI_OVER_2 + np.log(v) - np.log(nu0))
    )
    log_rho = (
        (1.0 - nu0) * _LOG2
        - special.gammaln(nu0)
        + nu0 * np.log(z)
        - z
        + log_kve
    )
    rho = np.exp(log_rho)
    rho = np.where(zero, np.ones_like(rho), rho)
    return np.clip(rho.reshape(out_shape), 0.0, 1.0)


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
    quadrature path. With ``"auto"``, NumPy uses SciPy's scaled Bessel function
    for scalar ``nu < 70`` and the uniform large-order expansion for scalar
    ``nu >= 70``. ``"quadrature"`` forces the SciPy path, and
    ``"uniform_asymptotic"`` explicitly selects the large-order expansion.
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
    if _use_uniform_asymptotic(nu_arr, large_nu_method):
        return _large_nu_uniform_correlation(q_b, nu_arr)
    return _bessel_matern_from_broadcast(q_b, nu_b)


__all__ = [
    "DEFAULT_QUADRATURE_NODES",
    "LARGE_NU_METHOD_AUTO",
    "LARGE_NU_METHOD_QUADRATURE",
    "LARGE_NU_METHOD_UNIFORM_ASYMPTOTIC",
    "matern_correlation_from_squared_distance",
]
