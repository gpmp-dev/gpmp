# gpmp/num/matern_torch.py
# --------------------------------------------------------------
# Author: Emmanuel Vazquez <emmanuel.vazquez@centralesupelec.fr>
# Copyright (c) 2022-2026, CentraleSupelec
# License: GPLv3 (see LICENSE)
# --------------------------------------------------------------
"""Torch Matérn correlation with differentiable continuous smoothness."""

from __future__ import annotations

import math
import statistics
import time
from typing import Any

import numpy as np
import torch

from gpmp.config import get_config

from .matern_recurrence_torch import (
    _order_is_stable_for_recurrence,
    matern_correlation_from_squared_distance_recurrence,
    matern_correlation_from_squared_distance_recurrence_value,
)

# Quadrature defaults.
DEFAULT_QUADRATURE_NODES = 160

# Half-integer closed-form detection.
HALF_INTEGER_ATOL = 1.0e-14

# Adaptive quadrature interval around the rightmost saddle.
_QUADRATURE_SADDLE_MARGIN = 6.0
_MAX_EXTENDED_T_MAX = 80.0
_QUADRATURE_INTERVAL_ERROR = (
    "positive z is too small for the supported quadrature interval; "
    "rescale the inputs or increase their numerical separation"
)

# Large-order policies.
LARGE_NU_UNIFORM_THRESHOLD = 70.0
LARGE_NU_METHOD_AUTO = "auto"
LARGE_NU_METHOD_QUADRATURE = "quadrature"
LARGE_NU_METHOD_UNIFORM_ASYMPTOTIC = "uniform_asymptotic"

_CALIBRATION_SIZES = (128, 256, 512, 1024, 2048, 4096, 8192, 16384)
_CALIBRATION_NU_VALUES = (0.35, 0.55, 1.37, 5.0, 20.3, 40.0, 69.9)

_LOG2 = 0.693147180559945309417232121458176568
_LOG_PI_OVER_2 = 0.451582705289454864726195229894882143
# Debye-polynomial coefficients from the SLATEC DASYIK implementation.
_UNIFORM_ASYMPTOTIC_COEFFICIENTS = (
    -2.08333333333333e-01,
    1.25000000000000e-01,
    3.34201388888889e-01,
    -4.01041666666667e-01,
    7.03125000000000e-02,
    -1.02581259645062e00,
    1.84646267361111e00,
    -8.91210937500000e-01,
    7.32421875000000e-02,
    4.66958442342625e00,
    -1.12070026162230e01,
    8.78912353515625e00,
    -2.36408691406250e00,
    1.12152099609375e-01,
    -2.82120725582002e01,
    8.46362176746007e01,
    -9.18182415432400e01,
    4.25349987453885e01,
    -7.36879435947963e00,
    2.27108001708984e-01,
    2.12570130039217e02,
    -7.65252468141182e02,
    1.05999045252800e03,
    -6.99579627376133e02,
    2.18190511744212e02,
    -2.64914304869516e01,
    5.72501420974731e-01,
    -1.91945766231841e03,
    8.06172218173731e03,
    -1.35865500064341e04,
    1.16553933368645e04,
    -5.30564697861340e03,
    1.20090291321635e03,
    -1.08090919788395e02,
    1.72772750258446e00,
    2.02042913309661e04,
    -9.69805983886375e04,
    1.92547001232532e05,
    -2.03400177280416e05,
    1.22200464983017e05,
    -4.11926549688976e04,
    7.10951430248936e03,
    -4.93915304773088e02,
    6.07404200127348e00,
    -2.42919187900551e05,
    1.31176361466298e06,
    -2.99801591853811e06,
    3.76327129765640e06,
    -2.81356322658653e06,
    1.26836527332162e06,
    -3.31645172484564e05,
    4.52187689813627e04,
    -2.49983048181121e03,
    2.43805296995561e01,
    3.28446985307204e06,
    -1.97068191184322e07,
    5.09526024926646e07,
    -7.41051482115327e07,
    6.63445122747290e07,
    -3.75671766607634e07,
    1.32887671664218e07,
    -2.78561812808645e06,
    3.08186404612662e05,
    -1.38860897537170e04,
    1.10017140269247e02,
)
_NODE_CACHE: dict[
    tuple[int, float, torch.dtype, str], tuple[torch.Tensor, torch.Tensor]
] = {}


def _dispatch_bucket_index(nu_value: float, upper_bounds: tuple[float, ...]) -> int:
    for index, upper_bound in enumerate(upper_bounds):
        if nu_value < upper_bound:
            return index
    raise ValueError("nu is outside the calibrated recurrence buckets.")


def _recurrence_min_numel(nu_value: float, requires_grad: bool):
    dispatch = get_config().matern_torch_dispatch
    if torch.get_num_threads() != dispatch.calibrated_num_threads:
        return None
    if dispatch.mode == "global":
        if requires_grad:
            return dispatch.global_gradient_min_numel
        return dispatch.global_value_min_numel

    bucket_index = _dispatch_bucket_index(
        nu_value, dispatch.nu_bucket_upper_bounds
    )
    if requires_grad:
        return dispatch.bucket_gradient_min_numel[bucket_index]
    return dispatch.bucket_value_min_numel[bucket_index]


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


def _quadrature_settings(
    orders: torch.Tensor,
    z: torch.Tensor,
    *,
    nodes: int,
    t_max: float,
) -> tuple[int, float]:
    """Resolve interval length and node count from saddle location and width."""

    if nodes < 2:
        raise ValueError("nodes must be at least 2")
    if t_max <= 0.0:
        raise ValueError("t_max must be positive")

    orders_b, z_b = torch.broadcast_tensors(orders, z)
    if torch.any(z_b <= 0.0):
        raise ValueError("quadrature requires positive z")

    saddle = torch.asinh(torch.abs(orders_b) / z_b)
    required_t_max = float(torch.max(saddle).detach().cpu()) + _QUADRATURE_SADDLE_MARGIN
    if not math.isfinite(required_t_max):
        raise ValueError(_QUADRATURE_INTERVAL_ERROR)

    base_t_max = float(t_max)
    interval_extended = required_t_max > base_t_max
    effective_t_max = float(math.ceil(required_t_max))
    if not interval_extended:
        effective_t_max = min(base_t_max, effective_t_max)
    if interval_extended and effective_t_max > _MAX_EXTENDED_T_MAX:
        raise ValueError(_QUADRATURE_INTERVAL_ERROR)

    max_order = max(float(torch.max(torch.abs(orders_b)).detach().cpu()), 1.0)
    base_density_nodes = math.ceil(int(nodes) * effective_t_max / base_t_max)
    min_nodes = math.ceil(2.0 * effective_t_max * math.sqrt(max_order))
    effective_nodes = max(2, base_density_nodes, min_nodes)
    if interval_extended:
        effective_nodes = max(2 * int(nodes), effective_nodes)
    if effective_nodes > int(nodes) or int(nodes) >= 16:
        effective_nodes = 16 * math.ceil(effective_nodes / 16)
    return effective_nodes, effective_t_max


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


def _use_uniform_asymptotic(nu: torch.Tensor, method: str) -> bool:
    if method not in (
        LARGE_NU_METHOD_AUTO,
        LARGE_NU_METHOD_QUADRATURE,
        LARGE_NU_METHOD_UNIFORM_ASYMPTOTIC,
    ):
        raise ValueError(
            "large_nu_method must be 'auto', 'quadrature', "
            "or 'uniform_asymptotic'"
        )
    if method == LARGE_NU_METHOD_QUADRATURE:
        return False

    eligible = nu.numel() == 1 and bool(
        nu.detach().reshape(()).item() >= LARGE_NU_UNIFORM_THRESHOLD
    )
    if method == LARGE_NU_METHOD_UNIFORM_ASYMPTOTIC and not eligible:
        raise ValueError(
            "uniform_asymptotic requires scalar nu >= "
            f"{LARGE_NU_UNIFORM_THRESHOLD:g}"
        )
    return eligible


def _large_nu_uniform_aux_tensors(
    q: torch.Tensor,
    nu: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Evaluate the normalized Matérn kernel by a uniform large-order expansion."""

    if torch.any(q < 0):
        raise ValueError("q must be nonnegative")
    if torch.any(nu <= 0):
        raise ValueError("nu must be positive")
    if nu.numel() != 1:
        raise ValueError("uniform large-order expansion requires scalar nu")

    q_b, _ = torch.broadcast_tensors(q, nu)
    out_shape = q_b.shape
    q_flat = q_b.reshape(-1)
    nu0 = nu.reshape(())
    zero = q_flat == 0.0
    safe_q = torch.where(zero, torch.ones_like(q_flat), q_flat)
    z = torch.sqrt(2.0 * nu0 * safe_q)

    u = z / nu0
    u_z = 1.0 / nu0
    u_nu = -u / nu0
    ra = torch.sqrt(1.0 + u.square())
    ra_z = (u / ra) * u_z
    ra_nu = (u / ra) * u_nu
    gln = torch.asinh(1.0 / u)
    gln_z = -u_z / (u * ra)
    gln_nu = -u_nu / (u * ra)
    h = 1.0 / (u + ra)
    h_z = -h.square() * (u_z + ra_z)
    h_nu = -h.square() * (u_nu + ra_nu)
    arg = nu0 * (gln - h)
    arg_z = nu0 * (gln_z - h_z)
    arg_nu = gln - h + nu0 * (gln_nu - h_nu)

    v = 1.0 / ra
    v_z = -v.square() * ra_z
    v_nu = -v.square() * ra_nu
    v2 = v.square()
    v2_z = 2.0 * v * v_z
    v2_nu = 2.0 * v * v_nu
    tau = -v / nu0
    tau_z = -v_z / nu0
    tau_nu = -v_nu / nu0 + v / nu0.square()

    series = torch.ones_like(z)
    series_z = torch.zeros_like(z)
    series_nu = torch.zeros_like(z)
    power = torch.ones_like(z)
    power_z = torch.zeros_like(z)
    power_nu = torch.zeros_like(z)
    coefficient_index = 0
    for degree in range(2, 12):
        polynomial = torch.as_tensor(
            _UNIFORM_ASYMPTOTIC_COEFFICIENTS[coefficient_index],
            dtype=z.dtype,
            device=z.device,
        )
        polynomial_z = torch.zeros_like(z)
        polynomial_nu = torch.zeros_like(z)
        coefficient_index += 1
        for _ in range(2, degree + 1):
            previous_polynomial = polynomial
            polynomial = (
                previous_polynomial * v2
                + _UNIFORM_ASYMPTOTIC_COEFFICIENTS[coefficient_index]
            )
            polynomial_z = polynomial_z * v2 + previous_polynomial * v2_z
            polynomial_nu = polynomial_nu * v2 + previous_polynomial * v2_nu
            coefficient_index += 1

        previous_power = power
        power = previous_power * tau
        power_z = power_z * tau + previous_power * tau_z
        power_nu = power_nu * tau + previous_power * tau_nu
        series = series + power * polynomial
        series_z = series_z + power_z * polynomial + power * polynomial_z
        series_nu = series_nu + power_nu * polynomial + power * polynomial_nu

    log_kve = (
        arg
        + torch.log(series)
        + 0.5 * (_LOG_PI_OVER_2 + torch.log(v) - torch.log(nu0))
    )
    dlogk_dz = arg_z + series_z / series + 0.5 * v_z / v
    dlogk_dnu = (
        arg_nu
        + series_nu / series
        + 0.5 * (v_nu / v - 1.0 / nu0)
    )

    log_rho = (
        (1.0 - nu0) * _LOG2
        - torch.lgamma(nu0)
        + nu0 * torch.log(z)
        - z
        + log_kve
    )
    dlogrho_dz = nu0 / z - 1.0 + dlogk_dz
    partial_dlogrho_dnu = (
        -_LOG2 - torch.digamma(nu0) + torch.log(z) + dlogk_dnu
    )
    rho = torch.exp(log_rho)
    drho_dz = rho * dlogrho_dz
    partial_drho_dnu = rho * partial_dlogrho_dnu
    drho_dq = drho_dz * nu0 / z
    drho_dnu = partial_drho_dnu + drho_dz * z / (2.0 * nu0)

    return {
        "rho": torch.where(zero, torch.ones_like(rho), rho).reshape(out_shape),
        "drho_dq": torch.where(zero, torch.zeros_like(drho_dq), drho_dq).reshape(
            out_shape
        ),
        "drho_dnu": torch.where(
            zero, torch.zeros_like(drho_dnu), drho_dnu
        ).reshape(out_shape),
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
    nodes, t_max = _quadrature_settings(
        nu_b, z_b, nodes=int(nodes), t_max=float(t_max)
    )
    q_nodes, log_weights = _quadrature_nodes(nodes, t_max, z_b.dtype, z_b.device)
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
    z_orders = z.reshape((1,) + tuple(z.shape))
    nodes, t_max = _quadrature_settings(
        orders, z_orders, nodes=int(nodes), t_max=float(t_max)
    )
    q_nodes, log_weights = _quadrature_nodes(nodes, t_max, z.dtype, z.device)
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
    nodes, t_max = _quadrature_settings(
        nu, z, nodes=int(nodes), t_max=float(t_max)
    )
    q_nodes, log_weights = _quadrature_nodes(nodes, t_max, z.dtype, z.device)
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
    nodes, t_max = _quadrature_settings(
        nu, z, nodes=int(nodes), t_max=float(t_max)
    )
    q_nodes, log_weights = _quadrature_nodes(nodes, t_max, z.dtype, z.device)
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
    orders = torch.stack((nu.reshape(()), nu.reshape(()) - 1.0))
    nodes, t_max = _quadrature_settings(
        orders.reshape(-1, 1), z.reshape(1, -1), nodes=int(nodes), t_max=float(t_max)
    )
    q_nodes, log_weights = _quadrature_nodes(nodes, t_max, z.dtype, z.device)
    t = q_nodes.reshape(-1, 1)
    log_w = log_weights.reshape(-1, 1)
    nu0 = nu.reshape(())
    base = log_w - z.reshape(1, -1) * (torch.cosh(t) - 1.0)
    nu_t = nu0 * t
    log_cosh_nu = _log_cosh(nu_t)
    log_terms = base + log_cosh_nu
    max_log_terms = torch.max(log_terms, dim=0).values
    weights = torch.exp(log_terms - max_log_terms.unsqueeze(0))
    weight_sum = torch.sum(weights, dim=0)
    log_kve = max_log_terms + torch.log(weight_sum)
    kminus_over_k = torch.sum(
        weights * torch.exp(_log_cosh((nu0 - 1.0) * t) - log_cosh_nu),
        dim=0,
    ) / weight_sum
    dlogk_dnu = torch.sum(weights * t * torch.tanh(nu_t), dim=0) / weight_sum
    return log_kve, kminus_over_k, dlogk_dnu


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
            nu,
            z_b,
            nodes=int(nodes),
            t_max=float(t_max),
        )

    out_shape = z_b.shape
    nu_flat = nu_b.reshape(-1)
    z_flat = z_b.reshape(-1)
    rho = torch.empty_like(z_flat)

    zero = z_flat == 0.0
    rho[zero] = 1.0

    quad = ~zero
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
    rho[zero] = 1.0

    quad = ~zero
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
            nu,
            z_b,
            nodes=int(nodes),
            t_max=float(t_max),
        )

    out_shape = z_b.shape
    nu_flat = nu_b.reshape(-1)
    z_flat = z_b.reshape(-1)

    rho = torch.empty_like(z_flat)
    drho_dz = torch.empty_like(z_flat)
    partial_drho_dnu = torch.empty_like(z_flat)

    zero = z_flat == 0.0
    rho[zero] = 1.0
    drho_dz[zero] = 0.0
    partial_drho_dnu[zero] = 0.0

    quad = ~zero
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
    rho[zero] = 1.0
    drho_dz[zero] = 0.0
    partial_drho_dnu[zero] = 0.0

    quad = ~zero
    if torch.any(quad):
        z_q = z_flat[quad]
        log_kve, kminus_over_k, dlogk_dnu = _scalar_nu_log_besselke_aux_quadrature(
            nu0, z_q, nodes=nodes, t_max=t_max
        )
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
    aux = _matern_correlation_z_aux_tensors(
        nu,
        z,
        nodes=int(nodes),
        t_max=float(t_max),
    )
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
        use_uniform_asymptotic: bool,
    ) -> torch.Tensor:
        if not (ctx.needs_input_grad[0] or ctx.needs_input_grad[1]):
            if half_integer_code:
                return _half_integer_squared_closed_form(q, int(half_integer_code))
            if use_uniform_asymptotic:
                return _large_nu_uniform_aux_tensors(q, nu)["rho"]
            q_b, nu_b = torch.broadcast_tensors(q, nu)
            z = torch.sqrt(2.0 * nu_b * q_b)
            return _matern_correlation_from_z(
                nu,
                z,
                nodes=int(nodes),
                t_max=float(t_max),
            )

        if half_integer_code and not ctx.needs_input_grad[1]:
            q_b, _ = torch.broadcast_tensors(q, nu)
            aux = _half_integer_squared_aux(q_b, int(half_integer_code))
        elif use_uniform_asymptotic:
            aux = _large_nu_uniform_aux_tensors(q, nu)
        else:
            aux = _matern_correlation_squared_aux_tensors(
                q,
                nu,
                nodes=int(nodes),
                t_max=float(t_max),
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


def _matern_correlation_from_squared_distance_nonrecurrence(
    q: torch.Tensor,
    nu: torch.Tensor,
    *,
    nodes: int,
    t_max: float,
    large_nu_method: str,
    half_integer_code: int,
) -> torch.Tensor:
    """Evaluate the closed-form, quadrature, or large-order path."""

    use_uniform_asymptotic = _use_uniform_asymptotic(nu, large_nu_method)
    if large_nu_method == LARGE_NU_METHOD_QUADRATURE or nu.requires_grad:
        half_integer_code = 0
    if half_integer_code and not (q.requires_grad or nu.requires_grad):
        return _half_integer_squared_closed_form(q, half_integer_code)

    return _MaternCorrelationSquaredDistanceFunction.apply(
        q,
        nu,
        int(nodes),
        float(t_max),
        int(half_integer_code),
        bool(use_uniform_asymptotic),
    )


def _matern_correlation_from_squared_distance_recurrence_or_fallback(
    q: Any,
    nu: Any,
    *,
    nodes: int = DEFAULT_QUADRATURE_NODES,
    t_max: float = 20.0,
    large_nu_method: str = LARGE_NU_METHOD_AUTO,
    derivative_order: int = 1,
) -> torch.Tensor:
    """Use the recurrence when its validated restrictions are met.

    ``derivative_order`` declares the order required by the caller. This
    dispatcher is private; the public function uses it for first derivatives.
    """

    dtype = _floating_dtype(q, nu)
    device = _device_from(q, nu)
    q_t = _as_floating_tensor(q, dtype=dtype, device=device)
    nu_t = _as_floating_tensor(nu, dtype=dtype, device=device)

    if torch.any(q_t < 0):
        raise ValueError("q must be nonnegative")
    if torch.any(nu_t <= 0):
        raise ValueError("nu must be positive")
    if derivative_order < 1:
        raise ValueError("derivative_order must be at least 1")

    half_integer_code = _fixed_half_integer_code(nu, nu_t)

    if (
        derivative_order > 1
        and large_nu_method
        in (LARGE_NU_METHOD_AUTO, LARGE_NU_METHOD_QUADRATURE)
    ):
        q_b, nu_b = torch.broadcast_tensors(q_t, nu_t)
        z = _custom_sqrt(2.0 * nu_b * q_b)
        return _matern_correlation_from_z(
            nu_t,
            z,
            nodes=int(nodes),
            t_max=float(t_max),
        )

    scalar_cpu_float64_recurrence = (
        derivative_order == 1
        and large_nu_method == LARGE_NU_METHOD_AUTO
        and q_t.device.type == "cpu"
        and q_t.dtype == torch.float64
        and nu_t.dtype == torch.float64
        and nu_t.numel() == 1
        and bool(
            0.0 < nu_t.detach().reshape(()).item() < LARGE_NU_UNIFORM_THRESHOLD
        )
    )
    requires_grad = q_t.requires_grad or nu_t.requires_grad
    nu_value = nu_t.detach().reshape(()).item() if nu_t.numel() == 1 else None
    recurrence_min_numel = (
        _recurrence_min_numel(nu_value, requires_grad)
        if scalar_cpu_float64_recurrence
        else None
    )
    recurrence_size_is_eligible = (
        recurrence_min_numel is not None and q_t.numel() >= recurrence_min_numel
    )
    value_recurrence_is_supported = (
        scalar_cpu_float64_recurrence
        and not requires_grad
        and not half_integer_code
    )
    derivative_recurrence_is_supported = (
        scalar_cpu_float64_recurrence
        and nu_value >= 0.5
        and requires_grad
        and not (half_integer_code and not nu_t.requires_grad)
        and _order_is_stable_for_recurrence(nu_t)
    )
    if recurrence_size_is_eligible and value_recurrence_is_supported:
        return matern_correlation_from_squared_distance_recurrence_value(q_t, nu_t)
    if recurrence_size_is_eligible and derivative_recurrence_is_supported:
        return matern_correlation_from_squared_distance_recurrence(q_t, nu_t)

    try:
        return _matern_correlation_from_squared_distance_nonrecurrence(
            q_t,
            nu_t,
            nodes=int(nodes),
            t_max=float(t_max),
            large_nu_method=large_nu_method,
            half_integer_code=int(half_integer_code),
        )
    except ValueError as exc:
        if large_nu_method != LARGE_NU_METHOD_AUTO or str(exc) != (
            _QUADRATURE_INTERVAL_ERROR
        ):
            raise
        if value_recurrence_is_supported:
            return matern_correlation_from_squared_distance_recurrence_value(
                q_t, nu_t
            )
        if derivative_recurrence_is_supported:
            return matern_correlation_from_squared_distance_recurrence(q_t, nu_t)
        raise


def matern_correlation_from_squared_distance(
    q: Any,
    nu: Any,
    *,
    nodes: int = DEFAULT_QUADRATURE_NODES,
    t_max: float = 20.0,
    large_nu_method: str = LARGE_NU_METHOD_AUTO,
) -> torch.Tensor:
    """Evaluate the normalized Matérn correlation from squared distance.

    ``q`` is the nonnegative squared scaled distance. At ``q == 0`` the
    backward pass uses the covariance-diagonal convention ``d rho / d q = 0``.
    With ``large_nu_method="auto"``, eligible scalar CPU float64 evaluations
    below the large-order threshold use a value-only recurrence or a recurrence
    with an explicit first derivative when the active calibrated size profile
    permits it. Fixed half-integer values without gradients use their closed
    forms. Scalar ``nu >= 70`` uses a uniform large-order expansion, and
    remaining cases use quadrature. Explicit ``"quadrature"`` bypasses the
    recurrence and half-integer shortcuts. Explicit ``"uniform_asymptotic"``
    requires scalar ``nu >= 70``.
    """

    return _matern_correlation_from_squared_distance_recurrence_or_fallback(
        q,
        nu,
        nodes=int(nodes),
        t_max=float(t_max),
        large_nu_method=large_nu_method,
    )


def _custom_sqrt(x: torch.Tensor) -> torch.Tensor:
    safe = torch.where(x == 0.0, torch.ones_like(x), x)
    return torch.where(x == 0.0, torch.zeros_like(x), torch.sqrt(safe))


def _paired_median_elapsed(
    recurrence_function,
    quadrature_function,
    warmup: int,
    repeat: int,
) -> tuple[float, float, float]:
    for _ in range(warmup):
        recurrence_function()
        quadrature_function()

    recurrence_elapsed = []
    quadrature_elapsed = []
    for index in range(repeat):
        methods = (
            (
                (recurrence_function, recurrence_elapsed),
                (quadrature_function, quadrature_elapsed),
            )
            if index % 2 == 0
            else (
                (quadrature_function, quadrature_elapsed),
                (recurrence_function, recurrence_elapsed),
            )
        )
        for function, elapsed in methods:
            start = time.perf_counter()
            function()
            elapsed.append(time.perf_counter() - start)
    paired_speedups = sorted(
        quadrature / recurrence
        for recurrence, quadrature in zip(
            recurrence_elapsed, quadrature_elapsed
        )
    )
    lower_quartile_index = (len(paired_speedups) - 1) // 4
    return (
        statistics.median(recurrence_elapsed),
        statistics.median(quadrature_elapsed),
        paired_speedups[lower_quartile_index],
    )


def _stable_dispatch_threshold(
    sizes: tuple[int, ...],
    speedups: tuple[float, ...],
    min_speedup: float,
):
    """Return the first stable size, or None when no tested size qualifies."""

    if len(sizes) != len(speedups) or not sizes:
        raise ValueError("sizes and speedups must be nonempty and have equal length.")
    for index, size in enumerate(sizes):
        if all(speedup >= min_speedup for speedup in speedups[index:]):
            return size
    return None


def _calibration_value(
    q: torch.Tensor, nu_value: float, method: str
) -> torch.Tensor:
    nu = torch.tensor(nu_value, dtype=torch.float64)
    with torch.no_grad():
        if method == "recurrence":
            return matern_correlation_from_squared_distance_recurrence_value(q, nu)
        return matern_correlation_from_squared_distance(
            q, nu, large_nu_method=LARGE_NU_METHOD_QUADRATURE
        )


def _calibration_gradient(
    q: torch.Tensor, nu_value: float, method: str
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    q_work = q.detach().requires_grad_(True)
    nu = torch.tensor(nu_value, dtype=torch.float64, requires_grad=True)
    if method == "recurrence":
        value = matern_correlation_from_squared_distance_recurrence(q_work, nu)
    else:
        value = matern_correlation_from_squared_distance(
            q_work,
            nu,
            large_nu_method=LARGE_NU_METHOD_QUADRATURE,
        )
    gradient_q, gradient_nu = torch.autograd.grad(value.sum(), (q_work, nu))
    return value.detach(), gradient_q.detach(), gradient_nu.detach()


def _calibrated_dispatch_profiles(
    rows: list[dict[str, Any]],
    sizes: tuple[int, ...],
    upper_bounds: tuple[float, ...],
    min_speedup: float,
) -> dict[str, Any]:
    profiles = {}
    for path in ("value", "gradient"):
        bucket_thresholds = []
        lower_bound = 0.0
        for upper_bound in upper_bounds:
            bucket_rows = [
                row
                for row in rows
                if row["path"] == path
                and lower_bound <= row["nu"] < upper_bound
            ]
            if not bucket_rows:
                raise ValueError(
                    f"nu_values do not populate the [{lower_bound:g}, "
                    f"{upper_bound:g}) {path} calibration bucket."
                )
            worst_speedups = tuple(
                min(
                    row["speedup"]
                    for row in bucket_rows
                    if row["size"] == size
                )
                for size in sizes
            )
            bucket_thresholds.append(
                _stable_dispatch_threshold(sizes, worst_speedups, min_speedup)
            )
            lower_bound = upper_bound
        global_threshold = (
            None
            if any(threshold is None for threshold in bucket_thresholds)
            else max(bucket_thresholds)
        )
        profiles[path] = {
            "global_min_numel": global_threshold,
            "bucket_min_numel": tuple(bucket_thresholds),
        }
    return profiles


def calibrate_matern_dispatch(
    *,
    sizes=None,
    nu_values=None,
    warmup: int = 2,
    repeat: int = 5,
    min_speedup: float = 1.5,
) -> dict[str, Any]:
    """Calibrate process-local Torch Matérn recurrence dispatch thresholds.

    The calibration compares the CPU float64 value-only and first-derivative
    recurrences with forced quadrature. Both the conservative global profile
    and the smoothness-bucket profile are updated atomically. The active
    dispatch mode is not changed.

    Parameters
    ----------
    sizes : sequence of int, optional
        Numbers of squared-distance values used for timing. Defaults to a
        maintained power-of-two grid from 128 to 16384.
    nu_values : sequence of float, optional
        Scalar smoothness values used to populate every configured bucket.
    warmup : int, default=2
        Untimed calls before each timing measurement.
    repeat : int, default=5
        Timed calls used to compute each median.
    min_speedup : float, default=1.5
        Minimum quadrature-to-recurrence timing ratio required at the selected
        threshold and every larger tested size.

    Returns
    -------
    dict
        Environment, timing, error, and calibrated-profile data.

    Notes
    -----
    Calibration is explicit and process-local. It uses the current Torch thread
    settings, does not write a persistent cache, and should be called before a
    parameter-selection or prediction workflow rather than during it.
    """

    sizes = _CALIBRATION_SIZES if sizes is None else tuple(int(v) for v in sizes)
    nu_values = (
        _CALIBRATION_NU_VALUES
        if nu_values is None
        else tuple(float(v) for v in nu_values)
    )
    if (
        not sizes
        or any(size <= 0 for size in sizes)
        or tuple(sorted(set(sizes))) != sizes
    ):
        raise ValueError("sizes must be a nonempty increasing sequence of integers.")
    if not nu_values or any(
        not 0.0 < nu < LARGE_NU_UNIFORM_THRESHOLD for nu in nu_values
    ):
        raise ValueError("nu_values must lie strictly between 0 and 70.")
    for nu in nu_values:
        if any(
            math.isclose(nu, fixed, rel_tol=0.0, abs_tol=HALF_INTEGER_ATOL)
            for fixed in (0.5, 1.5, 2.5)
        ):
            raise ValueError(
                "nu_values must exclude fixed half-integer closed-form orders."
            )
    if warmup < 0 or repeat <= 0:
        raise ValueError("warmup must be nonnegative and repeat must be positive.")
    if min_speedup <= 1.0:
        raise ValueError("min_speedup must be greater than 1.")

    dispatch = get_config().matern_torch_dispatch
    upper_bounds = dispatch.nu_bucket_upper_bounds
    rows = []
    for size in sizes:
        q = torch.logspace(-8.0, 2.0, size, dtype=torch.float64)
        for nu_value in nu_values:
            recurrence_value = _calibration_value(q, nu_value, "recurrence")
            quadrature_value = _calibration_value(q, nu_value, "quadrature")
            if not torch.allclose(
                recurrence_value,
                quadrature_value,
                rtol=1.0e-10,
                atol=5.0e-12,
            ):
                raise RuntimeError(
                    f"Matérn value calibration failed at size={size}, nu={nu_value:g}."
                )
            recurrence_time, quadrature_time, conservative_speedup = (
                _paired_median_elapsed(
                    lambda: _calibration_value(q, nu_value, "recurrence"),
                    lambda: _calibration_value(q, nu_value, "quadrature"),
                    warmup,
                    repeat,
                )
            )
            rows.append(
                {
                    "path": "value",
                    "size": size,
                    "nu": nu_value,
                    "recurrence_seconds": recurrence_time,
                    "quadrature_seconds": quadrature_time,
                    "median_speedup": quadrature_time / recurrence_time,
                    "speedup": conservative_speedup,
                    "max_abs_error": float(
                        torch.max(torch.abs(recurrence_value - quadrature_value))
                    ),
                }
            )

            if nu_value < 0.5:
                continue
            nu = torch.tensor(nu_value, dtype=torch.float64)
            if not _order_is_stable_for_recurrence(nu):
                continue
            recurrence_gradient = _calibration_gradient(
                q, nu_value, "recurrence"
            )
            quadrature_gradient = _calibration_gradient(
                q, nu_value, "quadrature"
            )
            for actual, reference in zip(
                recurrence_gradient, quadrature_gradient
            ):
                if not torch.allclose(
                    actual,
                    reference,
                    rtol=2.0e-7,
                    atol=2.0e-8,
                ):
                    raise RuntimeError(
                        "Matérn gradient calibration failed at "
                        f"size={size}, nu={nu_value:g}."
                    )
            recurrence_time, quadrature_time, conservative_speedup = (
                _paired_median_elapsed(
                    lambda: _calibration_gradient(q, nu_value, "recurrence"),
                    lambda: _calibration_gradient(q, nu_value, "quadrature"),
                    warmup,
                    repeat,
                )
            )
            rows.append(
                {
                    "path": "gradient",
                    "size": size,
                    "nu": nu_value,
                    "recurrence_seconds": recurrence_time,
                    "quadrature_seconds": quadrature_time,
                    "median_speedup": quadrature_time / recurrence_time,
                    "speedup": conservative_speedup,
                    "max_abs_error": max(
                        float(torch.max(torch.abs(actual - reference)))
                        for actual, reference in zip(
                            recurrence_gradient, quadrature_gradient
                        )
                    ),
                }
            )

    profiles = _calibrated_dispatch_profiles(
        rows, sizes, upper_bounds, min_speedup
    )
    dispatch.update_profiles(
        calibrated_num_threads=torch.get_num_threads(),
        global_value_min_numel=profiles["value"]["global_min_numel"],
        global_gradient_min_numel=profiles["gradient"]["global_min_numel"],
        nu_bucket_upper_bounds=upper_bounds,
        bucket_value_min_numel=profiles["value"]["bucket_min_numel"],
        bucket_gradient_min_numel=profiles["gradient"]["bucket_min_numel"],
    )
    return {
        "environment": {
            "torch_version": torch.__version__,
            "device": "cpu",
            "dtype": "float64",
            "num_threads": torch.get_num_threads(),
        },
        "configuration": {
            "sizes": sizes,
            "nu_values": nu_values,
            "warmup": warmup,
            "repeat": repeat,
            "min_speedup": min_speedup,
            "active_mode": dispatch.mode,
        },
        "profiles": profiles,
        "timings": rows,
    }


__all__ = [
    "DEFAULT_QUADRATURE_NODES",
    "LARGE_NU_METHOD_AUTO",
    "LARGE_NU_METHOD_QUADRATURE",
    "LARGE_NU_METHOD_UNIFORM_ASYMPTOTIC",
    "matern_correlation_from_squared_distance",
]
