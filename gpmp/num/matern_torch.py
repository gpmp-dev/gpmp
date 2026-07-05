# gpmp/num/matern_torch.py
# --------------------------------------------------------------
# Author: Emmanuel Vazquez <emmanuel.vazquez@centralesupelec.fr>
# Copyright (c) 2022-2026, CentraleSupelec
# License: GPLv3 (see LICENSE)
# --------------------------------------------------------------
"""Torch Matérn correlation with differentiable continuous smoothness."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch

# Quadrature defaults.
DEFAULT_QUADRATURE_NODES = 192
REFERENCE_QUADRATURE_NODES = 512

# Half-integer closed-form detection.
HALF_INTEGER_ATOL = 1.0e-14

# Small-z regional approximation.
SMALL_Z_SERIES_CUTOFF = 0.5
SMALL_Z_INTEGER_MARGIN = 0.15
SMALL_Z_SERIES_TERMS = 6
SMALL_Z_MIN_FRACTION = 0.25

# Large-z regional approximation.
LARGE_Z_ASYMPTOTIC_CUTOFF = 30.0
LARGE_Z_MIN_Z_OVER_NU = 3.0
LARGE_Z_ASYMPTOTIC_TERMS = 6
TAIL_ZERO_LOG_RHO = math.log(1.0e-12)

# Large-nu interpolation.
LARGE_NU_INTERP_THRESHOLD = 20.0
LARGE_NU_METHOD_QUADRATURE = "quadrature"
LARGE_NU_METHOD_HALF_INTEGER_INTERP = "half_integer_interp"

_LOG2 = 0.693147180559945309417232121458176568
_NODE_CACHE: dict[
    tuple[int, float, torch.dtype, str], tuple[torch.Tensor, torch.Tensor]
] = {}


def _quadrature_nodes(
    n_nodes: int, t_max: float, dtype: torch.dtype, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    if n_nodes < 2:
        raise ValueError("n_nodes must be at least 2")
    if t_max <= 0.0:
        raise ValueError("t_max must be positive")

    key = (int(n_nodes), float(t_max), dtype, str(device))
    cached = _NODE_CACHE.get(key)
    if cached is not None:
        return cached

    nodes_np, weights_np = np.polynomial.legendre.leggauss(int(n_nodes))
    nodes_np = 0.5 * float(t_max) * (nodes_np + 1.0)
    weights_np = 0.5 * float(t_max) * weights_np

    nodes = torch.as_tensor(nodes_np, dtype=dtype, device=device)
    log_weights = torch.log(torch.as_tensor(weights_np, dtype=dtype, device=device))
    _NODE_CACHE[key] = (nodes, log_weights)
    return nodes, log_weights


def _node_view(values: torch.Tensor, target_ndim: int) -> torch.Tensor:
    return values.reshape((values.numel(),) + (1,) * target_ndim)


def _log_cosh(z: torch.Tensor) -> torch.Tensor:
    az = torch.abs(z)
    return az + torch.log1p(torch.exp(-2.0 * az)) - _LOG2


def _log_sinh_abs_from_abs(az: torch.Tensor) -> torch.Tensor:
    return az + torch.log(-torch.expm1(-2.0 * az)) - _LOG2


def _floating_dtype(*values: Any) -> torch.dtype:
    dtype: torch.dtype | None = None
    for value in values:
        if torch.is_tensor(value) and value.is_floating_point():
            dtype = (
                value.dtype
                if dtype is None
                else torch.promote_types(dtype, value.dtype)
            )
    if dtype is None or dtype not in (torch.float32, torch.float64):
        dtype = torch.float64
    return dtype


def _device_from(*values: Any) -> torch.device:
    device: torch.device | None = None
    for value in values:
        if torch.is_tensor(value):
            if device is None:
                device = value.device
            elif value.device != device:
                raise ValueError("all tensor inputs must be on the same device")
    return torch.device("cpu") if device is None else device


def _as_floating_tensor(
    value: Any, *, dtype: torch.dtype, device: torch.device
) -> torch.Tensor:
    if torch.is_tensor(value):
        tensor = value
        if not tensor.is_floating_point():
            tensor = tensor.to(dtype=dtype)
        return tensor.to(dtype=dtype, device=device)
    return torch.as_tensor(value, dtype=dtype, device=device)


def _fixed_scalar_nu(nu: Any, nu_t: torch.Tensor) -> float | None:
    if not torch.is_tensor(nu):
        return float(nu)
    if nu_t.requires_grad or nu_t.device.type != "cpu":
        return None
    if nu_t.numel() != 1:
        return None
    return float(nu_t.detach().item())


def _fixed_half_integer_code(nu: Any, nu_t: torch.Tensor) -> int:
    value = _fixed_scalar_nu(nu, nu_t)
    if value is None:
        return 0
    if math.isclose(value, 0.5, rel_tol=0.0, abs_tol=HALF_INTEGER_ATOL):
        return 1
    if math.isclose(value, 1.5, rel_tol=0.0, abs_tol=HALF_INTEGER_ATOL):
        return 3
    if math.isclose(value, 2.5, rel_tol=0.0, abs_tol=HALF_INTEGER_ATOL):
        return 5
    return 0


def _half_integer_squared_closed_form(
    q: torch.Tensor,
    code: int,
) -> torch.Tensor:
    if code == 1:
        z = _custom_sqrt(q)
        return torch.exp(-z)
    if code == 3:
        z = _custom_sqrt(3.0 * q)
        return (1.0 + z) * torch.exp(-z)
    if code == 5:
        z = _custom_sqrt(5.0 * q)
        return (1.0 + z + z.square() / 3.0) * torch.exp(-z)
    raise ValueError(f"unsupported half-integer code: {code}")


def _half_integer_squared_aux(
    q: torch.Tensor,
    code: int,
) -> dict[str, torch.Tensor]:
    zero = q == 0.0
    if code == 1:
        z = _custom_sqrt(q)
        rho = torch.exp(-z)
        safe_z = torch.where(zero, torch.ones_like(z), z)
        drho_dq = -rho / (2.0 * safe_z)
    elif code == 3:
        z = _custom_sqrt(3.0 * q)
        exp_neg_z = torch.exp(-z)
        rho = (1.0 + z) * exp_neg_z
        drho_dq = -1.5 * exp_neg_z
    elif code == 5:
        z = _custom_sqrt(5.0 * q)
        exp_neg_z = torch.exp(-z)
        rho = (1.0 + z + z.square() / 3.0) * exp_neg_z
        drho_dq = -(5.0 / 6.0) * (1.0 + z) * exp_neg_z
    else:
        raise ValueError(f"unsupported half-integer code: {code}")

    return {
        "rho": rho,
        "drho_dq": torch.where(zero, torch.zeros_like(drho_dq), drho_dq),
        "drho_dnu": torch.zeros_like(q),
    }


def _validate_large_nu_method(method: str) -> str:
    if method not in (LARGE_NU_METHOD_QUADRATURE, LARGE_NU_METHOD_HALF_INTEGER_INTERP):
        raise ValueError(
            "large_nu_method must be 'quadrature' or 'half_integer_interp'"
        )
    return method


def _large_nu_interp_is_active(nu: torch.Tensor, method: str) -> bool:
    if method != LARGE_NU_METHOD_HALF_INTEGER_INTERP:
        return False
    if nu.numel() != 1:
        return False
    return bool(nu.detach().reshape(()).item() >= LARGE_NU_INTERP_THRESHOLD)


def _adjacent_half_integer_knots(nu: torch.Tensor) -> torch.Tensor:
    nu_value = float(nu.detach().reshape(()).item())
    lower_p = math.floor(nu_value - 0.5)
    ps = [max(0, lower_p), max(0, lower_p + 1)]
    return torch.as_tensor(
        [float(p) + 0.5 for p in ps],
        dtype=nu.dtype,
        device=nu.device,
    )


def _half_integer_squared_value_and_dq(
    q: torch.Tensor,
    nu_half: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    p = int(round(float(nu_half.detach().item()) - 0.5))
    if p < 0:
        raise ValueError("half-integer knot must be positive")

    zero = q == 0.0
    z = torch.sqrt((2.0 * nu_half) * q)
    poly = torch.ones_like(q)
    dpoly_dz = torch.zeros_like(q)
    z_power = torch.ones_like(q)
    coeff = 1.0
    for j in range(1, p + 1):
        coeff *= 2.0 * (p - j + 1) / (j * (2 * p - j + 1))
        z_power = z_power * z
        poly = poly + coeff * z_power
        safe_z = torch.where(zero, torch.ones_like(z), z)
        dpoly_dz = dpoly_dz + float(j) * coeff * z_power / safe_z

    rho = torch.exp(-z) * poly
    drho_dz = torch.exp(-z) * (dpoly_dz - poly)
    safe_z = torch.where(zero, torch.ones_like(z), z)
    drho_dq = drho_dz * nu_half / safe_z
    drho_dq = torch.where(zero, torch.zeros_like(drho_dq), drho_dq)
    return rho, drho_dq


def _large_nu_half_integer_interp_aux_tensors(
    q: torch.Tensor,
    nu: torch.Tensor,
) -> dict[str, torch.Tensor]:
    if torch.any(q < 0):
        raise ValueError("q must be nonnegative")
    if torch.any(nu <= 0):
        raise ValueError("nu must be positive")
    if nu.numel() != 1:
        raise ValueError("large-nu interpolation requires scalar nu")

    q_b, _ = torch.broadcast_tensors(q, nu)
    q_flat = q_b.reshape(-1)
    out_shape = q_b.shape
    nu0 = nu.reshape(())
    knots = _adjacent_half_integer_knots(nu0)
    low, high = knots[0], knots[1]
    width = high - low
    weight_high = (nu0 - low) / width
    weight_low = 1.0 - weight_high

    rho_low, drho_dq_low = _half_integer_squared_value_and_dq(q_flat, low)
    rho_high, drho_dq_high = _half_integer_squared_value_and_dq(q_flat, high)
    rho = weight_low * rho_low + weight_high * rho_high
    drho_dq = weight_low * drho_dq_low + weight_high * drho_dq_high
    drho_dnu = (rho_high - rho_low) / width

    zero = q_flat == 0.0
    rho = torch.where(zero, torch.ones_like(rho), rho)
    drho_dq = torch.where(zero, torch.zeros_like(drho_dq), drho_dq)
    drho_dnu = torch.where(zero, torch.zeros_like(drho_dnu), drho_dnu)
    return {
        "rho": rho.reshape(out_shape),
        "drho_dq": drho_dq.reshape(out_shape),
        "drho_dnu": drho_dnu.reshape(out_shape),
    }


def _log_besselke_quadrature(
    nu: torch.Tensor,
    z: torch.Tensor,
    *,
    nodes: int,
    t_max: float,
) -> torch.Tensor:
    """Return log(exp(z) * K_nu(z)) by fixed quadrature.

    The scaled representation keeps the exponential decay ``exp(-z)`` out of
    the quadrature sum:

        exp(z) K_nu(z) = int_0^inf exp(-z (cosh(t)-1)) cosh(nu t) dt
    """

    nu_b, z_b = torch.broadcast_tensors(nu, z)
    q_nodes, log_weights = _quadrature_nodes(
        int(nodes), float(t_max), z_b.dtype, z_b.device
    )
    t = _node_view(q_nodes, nu_b.dim())
    log_w = _node_view(log_weights, nu_b.dim())
    log_terms = (
        log_w
        - z_b.unsqueeze(0) * (torch.cosh(t) - 1.0)
        + _log_cosh(nu_b.unsqueeze(0) * t)
    )
    return torch.logsumexp(log_terms, dim=0)


def _log_besselke_orders(
    orders: torch.Tensor,
    z: torch.Tensor,
    *,
    nodes: int,
    t_max: float,
) -> torch.Tensor:
    q_nodes, log_weights = _quadrature_nodes(
        int(nodes), float(t_max), z.dtype, z.device
    )
    t = _node_view(q_nodes, orders.dim())
    log_w = _node_view(log_weights, orders.dim())
    z_view = z.reshape((1, 1) + tuple(z.shape))
    log_terms = (
        log_w - z_view * (torch.cosh(t) - 1.0) + _log_cosh(orders.unsqueeze(0) * t)
    )
    return torch.logsumexp(log_terms, dim=0)


def _log_dkve_dnu_quadrature(
    nu: torch.Tensor,
    z: torch.Tensor,
    *,
    nodes: int,
    t_max: float,
) -> torch.Tensor:
    q_nodes, log_weights = _quadrature_nodes(
        int(nodes), float(t_max), z.dtype, z.device
    )
    t = _node_view(q_nodes, nu.dim())
    log_w = _node_view(log_weights, nu.dim())
    nu_view = nu.unsqueeze(0)
    z_view = z.unsqueeze(0)
    log_terms = (
        log_w
        - z_view * (torch.cosh(t) - 1.0)
        + torch.log(t)
        + _log_sinh_abs_from_abs(torch.abs(nu_view * t))
    )
    return torch.logsumexp(log_terms, dim=0)


def _scalar_nu_log_besselke_quadrature(
    nu: torch.Tensor,
    z: torch.Tensor,
    *,
    nodes: int,
    t_max: float,
) -> torch.Tensor:
    q_nodes, log_weights = _quadrature_nodes(
        int(nodes), float(t_max), z.dtype, z.device
    )
    t = q_nodes.reshape(-1, 1)
    log_w = log_weights.reshape(-1, 1)
    base = log_w - z.reshape(1, -1) * (torch.cosh(t) - 1.0)
    log_terms = base + _log_cosh(nu.reshape(()) * t)
    return torch.logsumexp(log_terms, dim=0)


def _scalar_nu_log_besselke_aux_quadrature(
    nu: torch.Tensor,
    z: torch.Tensor,
    *,
    nodes: int,
    t_max: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    q_nodes, log_weights = _quadrature_nodes(
        int(nodes), float(t_max), z.dtype, z.device
    )
    t = q_nodes.reshape(-1, 1)
    log_w = log_weights.reshape(-1, 1)
    nu0 = nu.reshape(())
    base = log_w - z.reshape(1, -1) * (torch.cosh(t) - 1.0)
    log_kve = torch.logsumexp(base + _log_cosh(nu0 * t), dim=0)
    log_kve_minus = torch.logsumexp(base + _log_cosh((nu0 - 1.0) * t), dim=0)
    log_dkve_dnu = torch.logsumexp(
        base + torch.log(t) + _log_sinh_abs_from_abs(torch.abs(nu0 * t)),
        dim=0,
    )
    return log_kve, log_kve_minus, log_dkve_dnu


def _small_z_series_mask(nu: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    distance_to_integer = torch.abs(nu - torch.round(nu))
    return (
        (z > 0.0)
        & (z <= SMALL_Z_SERIES_CUTOFF)
        & (distance_to_integer >= SMALL_Z_INTEGER_MARGIN)
    )


def _small_z_series_is_worthwhile(small: torch.Tensor, active: torch.Tensor) -> bool:
    small_count = torch.count_nonzero(small)
    if not bool(small_count):
        return False
    active_count = torch.count_nonzero(active)
    return bool(
        small_count.to(torch.float64)
        >= SMALL_Z_MIN_FRACTION * active_count.to(torch.float64)
    )


def _small_z_matern_series(
    nu: torch.Tensor,
    z: torch.Tensor,
    *,
    terms: int = SMALL_Z_SERIES_TERMS,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return rho, d rho / d z, and partial d rho / d nu at fixed z."""

    q = 0.25 * z.square()
    inv_z = 1.0 / z

    s1 = torch.ones_like(z)
    ds1_dz = torch.zeros_like(z)
    ds1_dnu = torch.zeros_like(z)
    term1 = torch.ones_like(z)
    h1 = torch.zeros_like(z)

    s2 = torch.ones_like(z)
    ds2_dz = torch.zeros_like(z)
    ds2_dnu = torch.zeros_like(z)
    term2 = torch.ones_like(z)
    h2 = torch.zeros_like(z)

    for k in range(1, int(terms) + 1):
        k_float = float(k)
        term1 = term1 * q / (k_float * (k_float - nu))
        h1 = h1 + 1.0 / (k_float - nu)
        s1 = s1 + term1
        ds1_dz = ds1_dz + term1 * (2.0 * k_float) * inv_z
        ds1_dnu = ds1_dnu + term1 * h1

        term2 = term2 * q / (k_float * (k_float + nu))
        h2 = h2 - 1.0 / (k_float + nu)
        s2 = s2 + term2
        ds2_dz = ds2_dz + term2 * (2.0 * k_float) * inv_z
        ds2_dnu = ds2_dnu + term2 * h2

    sin_pi_nu = torch.sin(math.pi * nu)
    cot_pi_nu = torch.cos(math.pi * nu) / sin_pi_nu
    log_z_over_2 = torch.log(z) - _LOG2
    coefficient = (
        -math.pi
        / (nu * sin_pi_nu * torch.exp(2.0 * torch.lgamma(nu)))
        * torch.exp(2.0 * nu * log_z_over_2)
    )
    dcoef_dz = coefficient * (2.0 * nu) * inv_z
    dcoef_dnu = coefficient * (
        -1.0 / nu - math.pi * cot_pi_nu - 2.0 * torch.digamma(nu) + 2.0 * log_z_over_2
    )

    rho = s1 + coefficient * s2
    drho_dz = ds1_dz + dcoef_dz * s2 + coefficient * ds2_dz
    partial_drho_dnu = ds1_dnu + dcoef_dnu * s2 + coefficient * ds2_dnu
    return rho, drho_dz, partial_drho_dnu


def _large_z_asymptotic(
    nu: torch.Tensor,
    z: torch.Tensor,
    *,
    terms: int = LARGE_Z_ASYMPTOTIC_TERMS,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return rho, d rho / dz, partial d rho / dnu, and log rho."""

    mu = 4.0 * nu.square()
    inv_z = 1.0 / z
    poly = torch.ones_like(z)
    dpoly_dz = torch.zeros_like(z)
    dpoly_dnu = torch.zeros_like(z)
    coeff = torch.ones_like(z)
    dcoeff_dnu = torch.zeros_like(z)

    for k in range(1, int(terms) + 1):
        k_float = float(k)
        factor = (mu - float((2 * k - 1) ** 2)) / (8.0 * k_float)
        dfactor_dnu = nu / k_float
        dcoeff_dnu = dcoeff_dnu * factor + coeff * dfactor_dnu
        coeff = coeff * factor
        z_power = inv_z**k
        poly = poly + coeff * z_power
        dpoly_dz = dpoly_dz - k_float * coeff * z_power * inv_z
        dpoly_dnu = dpoly_dnu + dcoeff_dnu * z_power

    log_poly = torch.log(poly)
    dlogpoly_dz = dpoly_dz / poly
    dlogpoly_dnu = dpoly_dnu / poly
    log_rho = (
        (1.0 - nu) * _LOG2
        - torch.lgamma(nu)
        + nu * torch.log(z)
        - z
        + 0.5 * (math.log(math.pi) - _LOG2 - torch.log(z))
        + log_poly
    )
    rho = torch.exp(log_rho)
    dlogrho_dz = -1.0 + (nu - 0.5) * inv_z + dlogpoly_dz
    partial_dlogrho_dnu = -_LOG2 - torch.digamma(nu) + torch.log(z) + dlogpoly_dnu
    return rho, rho * dlogrho_dz, rho * partial_dlogrho_dnu, log_rho


def _matern_correlation_from_z(
    nu: torch.Tensor,
    z: torch.Tensor,
    *,
    nodes: int,
    t_max: float,
) -> torch.Tensor:
    if torch.any(nu <= 0):
        raise ValueError("nu must be positive")
    if torch.any(z < 0):
        raise ValueError("z must be nonnegative")

    nu_b, z_b = torch.broadcast_tensors(nu, z)
    if nu.numel() == 1:
        return _matern_correlation_from_z_scalar_nu(
            nu, z_b, nodes=int(nodes), t_max=float(t_max)
        )

    out_shape = z_b.shape
    nu_flat = nu_b.reshape(-1)
    z_flat = z_b.reshape(-1)
    rho = torch.empty_like(z_flat)

    zero = z_flat == 0.0
    active = ~zero
    rho[zero] = 1.0

    small = _small_z_series_mask(nu_flat, z_flat)
    if not _small_z_series_is_worthwhile(small, active):
        small = torch.zeros_like(small)
    if torch.any(small):
        rho[small] = _small_z_matern_series(nu_flat[small], z_flat[small])[0]

    remaining = ~(zero | small)
    large = (
        remaining
        & (z_flat >= LARGE_Z_ASYMPTOTIC_CUTOFF)
        & (z_flat >= LARGE_Z_MIN_Z_OVER_NU * nu_flat)
    )
    if torch.any(large):
        rho_l, _, _, log_rho_l = _large_z_asymptotic(nu_flat[large], z_flat[large])
        rho[large] = torch.where(
            log_rho_l < TAIL_ZERO_LOG_RHO,
            torch.zeros_like(rho_l),
            rho_l,
        )

    quad = ~(zero | small | large)
    if torch.any(quad):
        nu_q = nu_flat[quad]
        z_q = z_flat[quad]
        log_kve = _log_besselke_quadrature(nu_q, z_q, nodes=nodes, t_max=t_max)
        log_rho = (
            (1.0 - nu_q) * _LOG2
            - torch.lgamma(nu_q)
            + nu_q * torch.log(z_q)
            - z_q
            + log_kve
        )
        rho[quad] = torch.exp(log_rho)

    return rho.reshape(out_shape)


def _matern_correlation_from_z_scalar_nu(
    nu: torch.Tensor,
    z: torch.Tensor,
    *,
    nodes: int,
    t_max: float,
) -> torch.Tensor:
    out_shape = z.shape
    nu0 = nu.reshape(())
    z_flat = z.reshape(-1)
    rho = torch.empty_like(z_flat)

    zero = z_flat == 0.0
    active = ~zero
    rho[zero] = 1.0

    small = _small_z_series_mask(nu0, z_flat)
    if not _small_z_series_is_worthwhile(small, active):
        small = torch.zeros_like(small)
    if torch.any(small):
        rho[small] = _small_z_matern_series(nu0, z_flat[small])[0]

    remaining = ~(zero | small)
    large = (
        remaining
        & (z_flat >= LARGE_Z_ASYMPTOTIC_CUTOFF)
        & (z_flat >= LARGE_Z_MIN_Z_OVER_NU * nu0)
    )
    if torch.any(large):
        rho_l, _, _, log_rho_l = _large_z_asymptotic(nu0, z_flat[large])
        rho[large] = torch.where(
            log_rho_l < TAIL_ZERO_LOG_RHO,
            torch.zeros_like(rho_l),
            rho_l,
        )

    quad = ~(zero | small | large)
    if torch.any(quad):
        z_q = z_flat[quad]
        log_kve = _scalar_nu_log_besselke_quadrature(nu0, z_q, nodes=nodes, t_max=t_max)
        log_rho = (
            (1.0 - nu0) * _LOG2
            - torch.lgamma(nu0)
            + nu0 * torch.log(z_q)
            - z_q
            + log_kve
        )
        rho[quad] = torch.exp(log_rho)

    return rho.reshape(out_shape)


def _matern_correlation_z_aux_tensors(
    nu: torch.Tensor,
    z: torch.Tensor,
    *,
    nodes: int,
    t_max: float,
) -> dict[str, torch.Tensor]:
    if torch.any(nu <= 0):
        raise ValueError("nu must be positive")
    if torch.any(z < 0):
        raise ValueError("z must be nonnegative")

    nu_b, z_b = torch.broadcast_tensors(nu, z)
    if nu.numel() == 1:
        return _matern_correlation_z_aux_tensors_scalar_nu(
            nu, z_b, nodes=int(nodes), t_max=float(t_max)
        )

    out_shape = z_b.shape
    nu_flat = nu_b.reshape(-1)
    z_flat = z_b.reshape(-1)

    rho = torch.empty_like(z_flat)
    drho_dz = torch.empty_like(z_flat)
    partial_drho_dnu = torch.empty_like(z_flat)

    zero = z_flat == 0.0
    active = ~zero
    rho[zero] = 1.0
    drho_dz[zero] = 0.0
    partial_drho_dnu[zero] = 0.0

    small = _small_z_series_mask(nu_flat, z_flat)
    if not _small_z_series_is_worthwhile(small, active):
        small = torch.zeros_like(small)
    if torch.any(small):
        nu_s = nu_flat[small]
        z_s = z_flat[small]
        rho_s, drho_dz_s, partial_drho_dnu_s = _small_z_matern_series(nu_s, z_s)
        rho[small] = rho_s
        drho_dz[small] = drho_dz_s
        partial_drho_dnu[small] = partial_drho_dnu_s

    remaining = ~(zero | small)
    large = (
        remaining
        & (z_flat >= LARGE_Z_ASYMPTOTIC_CUTOFF)
        & (z_flat >= LARGE_Z_MIN_Z_OVER_NU * nu_flat)
    )
    if torch.any(large):
        nu_l = nu_flat[large]
        z_l = z_flat[large]
        rho_l, drho_dz_l, partial_drho_dnu_l, log_rho_l = _large_z_asymptotic(nu_l, z_l)
        tail_zero = log_rho_l < TAIL_ZERO_LOG_RHO
        rho_l = torch.where(tail_zero, torch.zeros_like(rho_l), rho_l)
        drho_dz_l = torch.where(tail_zero, torch.zeros_like(drho_dz_l), drho_dz_l)
        partial_drho_dnu_l = torch.where(
            tail_zero,
            torch.zeros_like(partial_drho_dnu_l),
            partial_drho_dnu_l,
        )
        rho[large] = rho_l
        drho_dz[large] = drho_dz_l
        partial_drho_dnu[large] = partial_drho_dnu_l

    quad = ~(zero | small | large)
    if torch.any(quad):
        nu_q = nu_flat[quad]
        z_q = z_flat[quad]
        orders = torch.stack((nu_q, nu_q - 1.0), dim=0)
        log_kve, log_kve_minus = _log_besselke_orders(
            orders, z_q, nodes=nodes, t_max=t_max
        )
        log_dkve_dnu = _log_dkve_dnu_quadrature(nu_q, z_q, nodes=nodes, t_max=t_max)

        kminus_over_k = torch.exp(log_kve_minus - log_kve)
        dlogk_dnu = torch.exp(log_dkve_dnu - log_kve)
        log_rho = (
            (1.0 - nu_q) * _LOG2
            - torch.lgamma(nu_q)
            + nu_q * torch.log(z_q)
            - z_q
            + log_kve
        )
        rho_q = torch.exp(log_rho)

        dlogrho_dz = -kminus_over_k
        partial_dlogrho_dnu = -_LOG2 - torch.digamma(nu_q) + torch.log(z_q) + dlogk_dnu

        rho[quad] = rho_q
        drho_dz[quad] = rho_q * dlogrho_dz
        partial_drho_dnu[quad] = rho_q * partial_dlogrho_dnu

    return {
        "rho": rho.reshape(out_shape),
        "drho_dz": drho_dz.reshape(out_shape),
        "partial_drho_dnu": partial_drho_dnu.reshape(out_shape),
    }


def _matern_correlation_z_aux_tensors_scalar_nu(
    nu: torch.Tensor,
    z: torch.Tensor,
    *,
    nodes: int,
    t_max: float,
) -> dict[str, torch.Tensor]:
    out_shape = z.shape
    nu0 = nu.reshape(())
    z_flat = z.reshape(-1)

    rho = torch.empty_like(z_flat)
    drho_dz = torch.empty_like(z_flat)
    partial_drho_dnu = torch.empty_like(z_flat)

    zero = z_flat == 0.0
    active = ~zero
    rho[zero] = 1.0
    drho_dz[zero] = 0.0
    partial_drho_dnu[zero] = 0.0

    small = _small_z_series_mask(nu0, z_flat)
    if not _small_z_series_is_worthwhile(small, active):
        small = torch.zeros_like(small)
    if torch.any(small):
        z_s = z_flat[small]
        rho_s, drho_dz_s, partial_drho_dnu_s = _small_z_matern_series(nu0, z_s)
        rho[small] = rho_s
        drho_dz[small] = drho_dz_s
        partial_drho_dnu[small] = partial_drho_dnu_s

    remaining = ~(zero | small)
    large = (
        remaining
        & (z_flat >= LARGE_Z_ASYMPTOTIC_CUTOFF)
        & (z_flat >= LARGE_Z_MIN_Z_OVER_NU * nu0)
    )
    if torch.any(large):
        z_l = z_flat[large]
        rho_l, drho_dz_l, partial_drho_dnu_l, log_rho_l = _large_z_asymptotic(nu0, z_l)
        tail_zero = log_rho_l < TAIL_ZERO_LOG_RHO
        rho[large] = torch.where(tail_zero, torch.zeros_like(rho_l), rho_l)
        drho_dz[large] = torch.where(tail_zero, torch.zeros_like(drho_dz_l), drho_dz_l)
        partial_drho_dnu[large] = torch.where(
            tail_zero,
            torch.zeros_like(partial_drho_dnu_l),
            partial_drho_dnu_l,
        )

    quad = ~(zero | small | large)
    if torch.any(quad):
        z_q = z_flat[quad]
        log_kve, log_kve_minus, log_dkve_dnu = _scalar_nu_log_besselke_aux_quadrature(
            nu0, z_q, nodes=nodes, t_max=t_max
        )

        kminus_over_k = torch.exp(log_kve_minus - log_kve)
        dlogk_dnu = torch.exp(log_dkve_dnu - log_kve)
        log_rho = (
            (1.0 - nu0) * _LOG2
            - torch.lgamma(nu0)
            + nu0 * torch.log(z_q)
            - z_q
            + log_kve
        )
        rho_q = torch.exp(log_rho)

        dlogrho_dz = -kminus_over_k
        partial_dlogrho_dnu = -_LOG2 - torch.digamma(nu0) + torch.log(z_q) + dlogk_dnu

        rho[quad] = rho_q
        drho_dz[quad] = rho_q * dlogrho_dz
        partial_drho_dnu[quad] = rho_q * partial_dlogrho_dnu

    return {
        "rho": rho.reshape(out_shape),
        "drho_dz": drho_dz.reshape(out_shape),
        "partial_drho_dnu": partial_drho_dnu.reshape(out_shape),
    }


def _matern_correlation_squared_aux_tensors(
    q: torch.Tensor,
    nu: torch.Tensor,
    *,
    nodes: int,
    t_max: float,
) -> dict[str, torch.Tensor]:
    if torch.any(q < 0):
        raise ValueError("q must be nonnegative")
    if torch.any(nu <= 0):
        raise ValueError("nu must be positive")

    q_b, nu_b = torch.broadcast_tensors(q, nu)
    z = torch.sqrt(2.0 * nu_b * q_b)
    aux = _matern_correlation_z_aux_tensors(nu, z, nodes=int(nodes), t_max=float(t_max))
    zero = z == 0.0
    safe_z = torch.where(zero, torch.ones_like(z), z)
    drho_dq = aux["drho_dz"] * nu_b / safe_z
    drho_dq = torch.where(zero, torch.zeros_like(drho_dq), drho_dq)
    drho_dnu = aux["partial_drho_dnu"] + aux["drho_dz"] * z / (2.0 * nu_b)

    return {
        "rho": aux["rho"],
        "drho_dq": drho_dq,
        "drho_dnu": drho_dnu,
    }


def _sum_to_input_shape(grad: torch.Tensor, shape: torch.Size) -> torch.Tensor:
    if grad.shape == shape:
        return grad
    return grad.sum_to_size(shape)


class _MaternCorrelationSquaredDistanceFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: torch.autograd.function.FunctionCtx,
        q: torch.Tensor,
        nu: torch.Tensor,
        nodes: int,
        t_max: float,
        half_integer_code: int,
        large_nu_method: str,
    ) -> torch.Tensor:
        large_nu_method = _validate_large_nu_method(str(large_nu_method))
        if not (ctx.needs_input_grad[0] or ctx.needs_input_grad[1]):
            if half_integer_code:
                return _half_integer_squared_closed_form(q, int(half_integer_code))
            if _large_nu_interp_is_active(nu, large_nu_method):
                return _large_nu_half_integer_interp_aux_tensors(q, nu)["rho"]
            q_b, nu_b = torch.broadcast_tensors(q, nu)
            z = torch.sqrt(2.0 * nu_b * q_b)
            return _matern_correlation_from_z(
                nu, z, nodes=int(nodes), t_max=float(t_max)
            )

        if half_integer_code and not ctx.needs_input_grad[1]:
            q_b, _ = torch.broadcast_tensors(q, nu)
            aux = _half_integer_squared_aux(q_b, int(half_integer_code))
        elif _large_nu_interp_is_active(nu, large_nu_method):
            aux = _large_nu_half_integer_interp_aux_tensors(q, nu)
        else:
            aux = _matern_correlation_squared_aux_tensors(
                q, nu, nodes=int(nodes), t_max=float(t_max)
            )
        ctx.q_shape = q.shape
        ctx.nu_shape = nu.shape
        ctx.save_for_backward(aux["drho_dq"], aux["drho_dnu"])
        return aux["rho"]

    @staticmethod
    def backward(
        ctx: torch.autograd.function.FunctionCtx,
        grad_output: torch.Tensor,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, None, None, None, None]:
        drho_dq, drho_dnu = ctx.saved_tensors
        grad_q = grad_output * drho_dq if ctx.needs_input_grad[0] else None
        grad_nu = grad_output * drho_dnu if ctx.needs_input_grad[1] else None
        if grad_q is not None:
            grad_q = _sum_to_input_shape(grad_q, ctx.q_shape)
        if grad_nu is not None:
            grad_nu = _sum_to_input_shape(grad_nu, ctx.nu_shape)
        return grad_q, grad_nu, None, None, None, None


def matern_correlation_from_squared_distance(
    q: Any,
    nu: Any,
    *,
    nodes: int = DEFAULT_QUADRATURE_NODES,
    t_max: float = 20.0,
    large_nu_method: str = LARGE_NU_METHOD_QUADRATURE,
) -> torch.Tensor:
    """Evaluate the normalized Matérn correlation from squared distance.

    ``q`` is the nonnegative squared scaled distance.  At ``q == 0`` the
    backward pass uses the covariance-diagonal convention ``d rho / d q = 0``.
    """

    large_nu_method = _validate_large_nu_method(large_nu_method)
    dtype = _floating_dtype(q, nu)
    device = _device_from(q, nu)
    q_t = _as_floating_tensor(q, dtype=dtype, device=device)
    nu_t = _as_floating_tensor(nu, dtype=dtype, device=device)

    if torch.any(q_t < 0):
        raise ValueError("q must be nonnegative")
    if torch.any(nu_t <= 0):
        raise ValueError("nu must be positive")

    half_integer_code = _fixed_half_integer_code(nu, nu_t)
    if half_integer_code and not (q_t.requires_grad or nu_t.requires_grad):
        return _half_integer_squared_closed_form(q_t, half_integer_code)
    if nu_t.requires_grad:
        half_integer_code = 0

    return _MaternCorrelationSquaredDistanceFunction.apply(
        q_t,
        nu_t,
        int(nodes),
        float(t_max),
        int(half_integer_code),
        large_nu_method,
    )


def _custom_sqrt(x: torch.Tensor) -> torch.Tensor:
    safe = torch.where(x == 0.0, torch.ones_like(x), x)
    return torch.where(x == 0.0, torch.zeros_like(x), torch.sqrt(safe))


__all__ = [
    "DEFAULT_QUADRATURE_NODES",
    "REFERENCE_QUADRATURE_NODES",
    "LARGE_NU_METHOD_QUADRATURE",
    "LARGE_NU_METHOD_HALF_INTEGER_INTERP",
    "matern_correlation_from_squared_distance",
]
