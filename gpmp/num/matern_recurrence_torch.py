# gpmp/num/matern_recurrence_torch.py
# --------------------------------------------------------------
# Author: Emmanuel Vazquez <emmanuel.vazquez@centralesupelec.fr>
# Copyright (c) 2022-2026, CentraleSupelec
# License: GPLv3 (see LICENSE)
# --------------------------------------------------------------
"""Private Torch evaluation of the Matérn recurrence.

The implementation reduces the Bessel order to ``[-1/2, 1/2)``, evaluates
the two starting orders with Temme, Miller, or large-argument formulas, then
lifts the order by recurrence. It provides separate value-only and
first-derivative paths for scalar ``nu`` and CPU float64. The custom backward
supplies first derivatives only.

This module is not exported through :mod:`gpmp.num`. The dispatcher in
``matern_torch`` retains the existing implementation for unsupported cases.
"""

from __future__ import annotations

import math

import torch


_LOG2 = math.log(2.0)
_SMALL_Z_LIMIT = 2.0
_LARGE_Z_LIMIT = 17.0
_MAX_SERIES_TERMS = 160
_MAX_MILLER_TERMS = 160
_MAX_ASYMPTOTIC_TERMS = 30
_EULER_GAMMA = 0.5772156649015328606

# The differentiated Miller construction is ill-conditioned immediately next
# to a reduced half-integer order. The dispatcher keeps that interval on the
# quadrature path, except at the exact half-integer where a closed form is used.
_HALF_INTEGER_BOUNDARY_WIDTH = 1.0e-7

# Coefficients used by BESKNU to remove cancellation in
# (1/Gamma(1-mu) - 1/Gamma(1+mu)) / (2*mu) near mu=0.
_TEMME_G1_COEFFICIENTS = (
    5.77215664901533e-01,
    -4.20026350340952e-02,
    -4.21977345555443e-02,
    7.21894324666300e-03,
    -2.15241674114900e-04,
    -2.01348547807000e-05,
    1.13302723200000e-06,
    6.11609500000000e-09,
)


def _require_supported_inputs(q: torch.Tensor, nu: torch.Tensor) -> None:
    if q.dtype != torch.float64 or q.device.type != "cpu":
        raise NotImplementedError(
            "the Matérn recurrence requires CPU float64 inputs"
        )
    if nu.dtype != torch.float64 or nu.device != q.device:
        raise NotImplementedError(
            "the Matérn recurrence requires CPU float64 inputs"
        )
    if nu.numel() != 1:
        raise NotImplementedError(
            "the Matérn recurrence requires one scalar nu"
        )
    if bool((nu.detach().reshape(()) <= 0.0).item()):
        raise ValueError("nu must be positive")
    if bool(torch.any(q.detach() < 0.0).item()):
        raise ValueError("q must be nonnegative")


def _reduced_order(nu: torch.Tensor) -> tuple[int, torch.Tensor]:
    integer_order = math.floor(float(nu.detach().reshape(()).item()) + 0.5)
    return integer_order, nu.reshape(()) - float(integer_order)


def _order_is_stable_for_recurrence(nu: torch.Tensor) -> bool:
    """Return whether the explicit derivative is stable at this scalar order."""

    if nu.numel() != 1:
        return False
    _, mu = _reduced_order(nu)
    distance = abs(abs(float(mu.detach().item())) - 0.5)
    exact_tolerance = 4.0 * torch.finfo(nu.dtype).eps
    return distance <= exact_tolerance or distance > _HALF_INTEGER_BOUNDARY_WIDTH


def _sinhc(x: torch.Tensor) -> torch.Tensor:
    """Return sinh(x)/x without cancellation at zero."""

    small = torch.abs(x) < 1.0e-4
    x2 = x.square()
    series = 1.0 + x2 / 6.0 + x2.square() / 120.0 + x2.pow(3) / 5040.0
    safe_x = torch.where(small, torch.ones_like(x), x)
    return torch.where(small, series, torch.sinh(x) / safe_x)


def _sinhc_with_derivative(
    x: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return sinh(x)/x and its derivative."""

    small = torch.abs(x) < 1.0e-4
    x2 = x.square()
    value_series = 1.0 + x2 / 6.0 + x2.square() / 120.0 + x2.pow(3) / 5040.0
    derivative_series = x / 3.0 + x * x2 / 30.0 + x * x2.square() / 840.0
    safe_x = torch.where(small, torch.ones_like(x), x)
    value = torch.sinh(x) / safe_x
    derivative = (safe_x * torch.cosh(x) - torch.sinh(x)) / safe_x.square()
    return (
        torch.where(small, value_series, value),
        torch.where(small, derivative_series, derivative),
    )


def _quotient_with_derivative(
    numerator: torch.Tensor,
    numerator_derivative: torch.Tensor,
    denominator: torch.Tensor,
    denominator_derivative: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    value = numerator / denominator
    derivative = (
        numerator_derivative - value * denominator_derivative
    ) / denominator
    return value, derivative


def _pi_mu_over_sin_pi_mu_with_derivative(
    mu: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return pi*mu/sin(pi*mu) and its derivative."""

    small = torch.abs(mu) < 1.0e-4
    mu2 = mu.square()
    pi2 = math.pi**2
    value_series = (
        1.0
        + pi2 * mu2 / 6.0
        + 7.0 * pi2**2 * mu2.square() / 360.0
        + 31.0 * pi2**3 * mu2.pow(3) / 15120.0
    )
    derivative_series = (
        pi2 * mu / 3.0
        + 7.0 * pi2**2 * mu * mu2 / 90.0
        + 31.0 * pi2**3 * mu * mu2.square() / 2520.0
    )
    angle = math.pi * mu
    safe_mu = torch.where(small, torch.ones_like(mu), mu)
    sine = torch.sin(angle)
    value = angle / sine
    derivative = value * (1.0 / safe_mu - math.pi / torch.tan(angle))
    return (
        torch.where(small, value_series, value),
        torch.where(small, derivative_series, derivative),
    )


def _temme_g1(mu: torch.Tensor) -> torch.Tensor:
    if bool((torch.abs(mu.detach()) > 0.1).item()):
        t1 = torch.exp(-torch.lgamma(1.0 - mu))
        t2 = torch.exp(-torch.lgamma(1.0 + mu))
        return (t1 - t2) / (2.0 * mu)

    mu2 = mu.square()
    power = torch.ones_like(mu)
    value = torch.as_tensor(
        _TEMME_G1_COEFFICIENTS[0], dtype=mu.dtype, device=mu.device
    )
    for coefficient in _TEMME_G1_COEFFICIENTS[1:]:
        power = power * mu2
        value = value + coefficient * power
    return -value


def _temme_g1_with_derivative(
    mu: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    if bool((torch.abs(mu.detach()) > 0.1).item()):
        t1 = torch.exp(-torch.lgamma(1.0 - mu))
        t2 = torch.exp(-torch.lgamma(1.0 + mu))
        dt1 = t1 * torch.digamma(1.0 - mu)
        dt2 = -t2 * torch.digamma(1.0 + mu)
        return _quotient_with_derivative(
            t1 - t2,
            dt1 - dt2,
            2.0 * mu,
            torch.full_like(mu, 2.0),
        )

    mu2 = mu.square()
    power = torch.ones_like(mu)
    value = torch.as_tensor(
        _TEMME_G1_COEFFICIENTS[0], dtype=mu.dtype, device=mu.device
    )
    derivative = torch.zeros_like(mu)
    for degree, coefficient in enumerate(_TEMME_G1_COEFFICIENTS[1:], start=1):
        power = power * mu2
        value = value + coefficient * power
        derivative = derivative + (
            2.0 * degree * coefficient * mu.pow(2 * degree - 1)
        )
    return -value, -derivative


def _scaled_exp1(x: torch.Tensor, tolerance: float) -> torch.Tensor:
    """Return exp(x) E1(x) for positive x without exponential overflow."""

    output = torch.empty_like(x)
    small = x <= 1.0
    if bool(torch.any(small).item()):
        xs = x[small]
        term = -xs
        series = term.clone()
        for k in range(2, _MAX_SERIES_TERMS + 1):
            term = term * (-xs / float(k))
            addition = term / float(k)
            series = series + addition
            if bool(torch.all(torch.abs(addition) <= tolerance).item()):
                break
        else:
            raise RuntimeError("scaled E1 power series did not converge")
        output[small] = torch.exp(xs) * (-_EULER_GAMMA - torch.log(xs) - series)

    large = ~small
    if bool(torch.any(large).item()):
        xl = x[large]
        tiny = torch.finfo(x.dtype).tiny / torch.finfo(x.dtype).eps
        b = xl + 1.0
        c = torch.full_like(xl, 1.0 / tiny)
        d = 1.0 / b
        value = d.clone()
        for k in range(1, _MAX_SERIES_TERMS + 1):
            a = -float(k * k)
            b = b + 2.0
            d = 1.0 / (a * d + b)
            c = b + a / c
            update = c * d
            value = value * update
            if bool(torch.all(torch.abs(update - 1.0) <= tolerance).item()):
                break
        else:
            raise RuntimeError("scaled E1 continued fraction did not converge")
        output[large] = value
    return output


def _small_argument_start(
    z: torch.Tensor, mu: torch.Tensor, tolerance: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return reduced-order scaled K values for z <= 2."""

    mu2 = mu.square()
    t1_gamma = torch.exp(-torch.lgamma(1.0 - mu))
    t2_gamma = torch.exp(-torch.lgamma(1.0 + mu))
    g1 = _temme_g1(mu)
    g2 = 0.5 * (t1_gamma + t2_gamma)

    rx = 2.0 / z
    log_rx = torch.log(rx)
    fmu = mu * log_rx
    fc = 1.0 / torch.sinc(mu)
    f = fc * (g1 * torch.cosh(fmu) + g2 * log_rx * _sinhc(fmu))
    exp_fmu = torch.exp(fmu)
    p = 0.5 * exp_fmu / t2_gamma
    q = 0.5 / (exp_fmu * t1_gamma)

    ak = torch.ones((), dtype=z.dtype, device=z.device)
    ck = torch.ones_like(z)
    bk = torch.ones((), dtype=z.dtype, device=z.device)
    s1 = f
    s2 = p.expand_as(z)
    cx = 0.25 * z.square()

    for _ in range(_MAX_SERIES_TERMS):
        f = (ak * f + p + q) / (bk - mu2)
        p = p / (ak - mu)
        q = q / (ak + mu)
        ck = ck * cx / ak
        term1 = ck * f
        s1 = s1 + term1
        term2 = ck * (p - ak * f)
        s2 = s2 + term2
        error = (
            torch.abs(term1) / (1.0 + torch.abs(s1))
            + torch.abs(term2) / (1.0 + torch.abs(s2))
        )
        if bool(torch.all(error <= tolerance).item()):
            break
        bk = bk + 2.0 * ak + 1.0
        ak = ak + 1.0
    else:
        raise RuntimeError("Temme series did not converge")

    scale = torch.exp(z)
    return s1 * scale, s2 * rx * scale


def _miller_start(
    z: torch.Tensor, mu: torch.Tensor, tolerance: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return reduced-order scaled K values for 2 < z <= 17."""

    mu2 = mu.square()
    etest = torch.cos(math.pi * mu) / (math.pi * z * tolerance)
    fks = torch.ones((), dtype=z.dtype, device=z.device)
    fhs = torch.full((), 0.25, dtype=z.dtype, device=z.device)
    fk = torch.zeros((), dtype=z.dtype, device=z.device)
    ck = 2.0 * z + 2.0
    p1 = torch.zeros_like(z)
    p2 = torch.ones_like(z)
    a_values: list[torch.Tensor] = []
    b_values: list[torch.Tensor] = []

    for _ in range(_MAX_MILLER_TERMS):
        fk = fk + 1.0
        ak = (fhs - mu2) / (fks + fk)
        bk = ck / (fk + 1.0)
        p1, p2 = p2, bk * p2 - ak * p1
        a_values.append(ak)
        b_values.append(bk)
        ck = ck + 2.0
        fks = fks + 2.0 * fk + 1.0
        fhs = fhs + 2.0 * fk
        if bool(torch.all(etest <= fk * p1).item()):
            break
    else:
        raise RuntimeError("Miller iteration did not converge")

    total = torch.ones_like(z)
    p1 = torch.zeros_like(z)
    p2 = torch.ones_like(z)
    for ak, bk in zip(reversed(a_values), reversed(b_values)):
        p1, p2 = p2, (bk * p2 - p1) / ak
        total = total + p2

    coefficient = math.sqrt(math.pi / 2.0) / torch.sqrt(z)
    k_mu = coefficient * p2 / total
    k_mu1 = k_mu * (z + mu + 0.5 - p1 / p2) / z
    return k_mu, k_mu1


def _large_argument_one_order(
    z: torch.Tensor, order: torch.Tensor, tolerance: float
) -> torch.Tensor:
    coefficient = math.sqrt(math.pi / 2.0) / torch.sqrt(z)
    order_term = (2.0 * order).square()
    ex = 8.0 * z
    series = torch.ones_like(z)
    term = torch.ones_like(z)
    dk = ex
    ak = torch.zeros((), dtype=z.dtype, device=z.device)
    sqk = torch.ones((), dtype=z.dtype, device=z.device)

    for _ in range(_MAX_ASYMPTOTIC_TERMS):
        term = term * (order_term - sqk) / dk
        series = series + term
        if bool(torch.all(torch.abs(term) <= tolerance).item()):
            break
        dk = dk + ex
        ak = ak + 8.0
        sqk = sqk + ak
    return coefficient * series


def _reduced_order_start(
    z: torch.Tensor, mu: torch.Tensor, tolerance: float
) -> tuple[torch.Tensor, torch.Tensor]:
    exact_half = math.isclose(
        float(mu.detach().item()),
        -0.5,
        rel_tol=0.0,
        abs_tol=4.0 * torch.finfo(z.dtype).eps,
    )
    if exact_half:
        value = math.sqrt(math.pi / 2.0) / torch.sqrt(z)
        return value, value

    k_mu = torch.empty_like(z)
    k_mu1 = torch.empty_like(z)
    small = z <= _SMALL_Z_LIMIT
    middle = (z > _SMALL_Z_LIMIT) & (z <= _LARGE_Z_LIMIT)
    large = z > _LARGE_Z_LIMIT
    if bool(torch.any(small).item()):
        k_mu[small], k_mu1[small] = _small_argument_start(
            z[small], mu, tolerance
        )
    if bool(torch.any(middle).item()):
        k_mu[middle], k_mu1[middle] = _miller_start(
            z[middle], mu, tolerance
        )
    if bool(torch.any(large).item()):
        k_mu[large] = _large_argument_one_order(z[large], mu, tolerance)
        k_mu1[large] = _large_argument_one_order(
            z[large], mu + 1.0, tolerance
        )
    return k_mu, k_mu1


def _small_argument_start_with_order_derivative(
    z: torch.Tensor, mu: torch.Tensor, tolerance: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return reduced-order scaled K values and their order derivatives."""

    mu2 = mu.square()
    dmu2 = 2.0 * mu
    t1_gamma = torch.exp(-torch.lgamma(1.0 - mu))
    t2_gamma = torch.exp(-torch.lgamma(1.0 + mu))
    dt1_gamma = t1_gamma * torch.digamma(1.0 - mu)
    dt2_gamma = -t2_gamma * torch.digamma(1.0 + mu)
    g1, dg1 = _temme_g1_with_derivative(mu)
    g2 = 0.5 * (t1_gamma + t2_gamma)
    dg2 = 0.5 * (dt1_gamma + dt2_gamma)

    rx = 2.0 / z
    log_rx = torch.log(rx)
    fmu = mu * log_rx
    dfmu = log_rx
    fc, dfc = _pi_mu_over_sin_pi_mu_with_derivative(mu)
    smu, dsmu_dfmu = _sinhc_with_derivative(fmu)
    dsmu = dsmu_dfmu * dfmu
    cosh_fmu = torch.cosh(fmu)
    sinh_fmu = torch.sinh(fmu)
    bracket = g1 * cosh_fmu + g2 * log_rx * smu
    dbracket = (
        dg1 * cosh_fmu
        + g1 * sinh_fmu * dfmu
        + dg2 * log_rx * smu
        + g2 * log_rx * dsmu
    )
    f = fc * bracket
    df = dfc * bracket + fc * dbracket

    exp_fmu = torch.exp(fmu)
    dexp_fmu = exp_fmu * dfmu
    p, dp = _quotient_with_derivative(
        0.5 * exp_fmu,
        0.5 * dexp_fmu,
        t2_gamma,
        dt2_gamma,
    )
    q_denominator = exp_fmu * t1_gamma
    dq_denominator = dexp_fmu * t1_gamma + exp_fmu * dt1_gamma
    q, dq = _quotient_with_derivative(
        torch.full_like(q_denominator, 0.5),
        torch.zeros_like(q_denominator),
        q_denominator,
        dq_denominator,
    )

    ak = torch.ones((), dtype=z.dtype, device=z.device)
    ck = torch.ones_like(z)
    bk = torch.ones((), dtype=z.dtype, device=z.device)
    s1 = f
    ds1 = df
    s2 = p.expand_as(z)
    ds2 = dp.expand_as(z)
    cx = 0.25 * z.square()

    for _ in range(_MAX_SERIES_TERMS):
        numerator = ak * f + p + q
        dnumerator = ak * df + dp + dq
        f, df = _quotient_with_derivative(
            numerator,
            dnumerator,
            bk - mu2,
            -dmu2,
        )
        p, dp = _quotient_with_derivative(
            p,
            dp,
            ak - mu,
            -torch.ones_like(mu),
        )
        q, dq = _quotient_with_derivative(
            q,
            dq,
            ak + mu,
            torch.ones_like(mu),
        )
        ck = ck * cx / ak
        term1 = ck * f
        dterm1 = ck * df
        s1 = s1 + term1
        ds1 = ds1 + dterm1
        term2 = ck * (p - ak * f)
        dterm2 = ck * (dp - ak * df)
        s2 = s2 + term2
        ds2 = ds2 + dterm2
        error = (
            torch.abs(term1) / (1.0 + torch.abs(s1))
            + torch.abs(term2) / (1.0 + torch.abs(s2))
        )
        if bool(torch.all(error <= tolerance).item()):
            break
        bk = bk + 2.0 * ak + 1.0
        ak = ak + 1.0
    else:
        raise RuntimeError("differentiated Temme series did not converge")

    scale = torch.exp(z)
    return s1 * scale, ds1 * scale, s2 * rx * scale, ds2 * rx * scale


def _miller_start_with_order_derivative(
    z: torch.Tensor, mu: torch.Tensor, tolerance: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Differentiate the Miller construction with respect to mu."""

    mu2 = mu.square()
    dmu2 = 2.0 * mu
    etest = torch.cos(math.pi * mu) / (math.pi * z * tolerance)
    fks = torch.ones((), dtype=z.dtype, device=z.device)
    fhs = torch.full((), 0.25, dtype=z.dtype, device=z.device)
    fk = torch.zeros((), dtype=z.dtype, device=z.device)
    ck = 2.0 * z + 2.0
    p1 = torch.zeros_like(z)
    dp1 = torch.zeros_like(z)
    p2 = torch.ones_like(z)
    dp2 = torch.zeros_like(z)
    a_values: list[tuple[torch.Tensor, torch.Tensor]] = []
    b_values: list[torch.Tensor] = []

    for _ in range(_MAX_MILLER_TERMS):
        fk = fk + 1.0
        denominator = fks + fk
        ak = (fhs - mu2) / denominator
        dak = -dmu2 / denominator
        bk = ck / (fk + 1.0)
        next_p2 = bk * p2 - ak * p1
        next_dp2 = bk * dp2 - dak * p1 - ak * dp1
        p1, p2 = p2, next_p2
        dp1, dp2 = dp2, next_dp2
        a_values.append((ak, dak))
        b_values.append(bk)
        ck = ck + 2.0
        fks = fks + 2.0 * fk + 1.0
        fhs = fhs + 2.0 * fk
        if bool(torch.all(etest <= fk * p1).item()):
            break
    else:
        raise RuntimeError("differentiated Miller iteration did not converge")

    total = torch.ones_like(z)
    dtotal = torch.zeros_like(z)
    p1 = torch.zeros_like(z)
    dp1 = torch.zeros_like(z)
    p2 = torch.ones_like(z)
    dp2 = torch.zeros_like(z)
    for (ak, dak), bk in zip(reversed(a_values), reversed(b_values)):
        numerator = bk * p2 - p1
        dnumerator = bk * dp2 - dp1
        next_p2, next_dp2 = _quotient_with_derivative(
            numerator, dnumerator, ak, dak
        )
        p1, p2 = p2, next_p2
        dp1, dp2 = dp2, next_dp2
        total = total + p2
        dtotal = dtotal + dp2

    coefficient = math.sqrt(math.pi / 2.0) / torch.sqrt(z)
    ratio, dratio = _quotient_with_derivative(p2, dp2, total, dtotal)
    k_mu = coefficient * ratio
    dk_mu = coefficient * dratio
    p_ratio, dp_ratio = _quotient_with_derivative(p1, dp1, p2, dp2)
    bracket = z + mu + 0.5 - p_ratio
    dbracket = 1.0 - dp_ratio
    k_mu1 = k_mu * bracket / z
    dk_mu1 = (dk_mu * bracket + k_mu * dbracket) / z
    return k_mu, dk_mu, k_mu1, dk_mu1


def _large_argument_one_order_with_order_derivative(
    z: torch.Tensor, order: torch.Tensor, tolerance: float
) -> tuple[torch.Tensor, torch.Tensor]:
    coefficient = math.sqrt(math.pi / 2.0) / torch.sqrt(z)
    order_term = (2.0 * order).square()
    dorder_term = 8.0 * order
    ex = 8.0 * z
    series = torch.ones_like(z)
    dseries = torch.zeros_like(z)
    term = torch.ones_like(z)
    dterm = torch.zeros_like(z)
    dk = ex
    ak = torch.zeros((), dtype=z.dtype, device=z.device)
    sqk = torch.ones((), dtype=z.dtype, device=z.device)

    for _ in range(_MAX_ASYMPTOTIC_TERMS):
        factor = (order_term - sqk) / dk
        dfactor = dorder_term / dk
        next_term = term * factor
        next_dterm = dterm * factor + term * dfactor
        term, dterm = next_term, next_dterm
        series = series + term
        dseries = dseries + dterm
        if bool(torch.all(torch.abs(term) <= tolerance).item()):
            break
        dk = dk + ex
        ak = ak + 8.0
        sqk = sqk + ak
    return coefficient * series, coefficient * dseries


def _half_integer_start_with_order_derivative(
    z: torch.Tensor, tolerance: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Use the exact order derivatives at mu=-1/2 and mu+1=1/2."""

    value_half = math.sqrt(math.pi / 2.0) / torch.sqrt(z)
    scaled_e1 = _scaled_exp1(2.0 * z, tolerance)
    derivative_minus_half = -value_half * scaled_e1
    derivative_half = value_half * scaled_e1
    return value_half, derivative_minus_half, value_half, derivative_half


def _reduced_order_start_with_order_derivative(
    z: torch.Tensor, mu: torch.Tensor, tolerance: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    exact_half = math.isclose(
        float(mu.detach().item()),
        -0.5,
        rel_tol=0.0,
        abs_tol=4.0 * torch.finfo(z.dtype).eps,
    )
    if exact_half:
        return _half_integer_start_with_order_derivative(z, tolerance)

    k_mu = torch.empty_like(z)
    dk_mu = torch.empty_like(z)
    k_mu1 = torch.empty_like(z)
    dk_mu1 = torch.empty_like(z)
    small = z <= _SMALL_Z_LIMIT
    middle = (z > _SMALL_Z_LIMIT) & (z <= _LARGE_Z_LIMIT)
    large = z > _LARGE_Z_LIMIT
    if bool(torch.any(small).item()):
        values = _small_argument_start_with_order_derivative(
            z[small], mu, tolerance
        )
        k_mu[small], dk_mu[small], k_mu1[small], dk_mu1[small] = values
    if bool(torch.any(middle).item()):
        values = _miller_start_with_order_derivative(z[middle], mu, tolerance)
        k_mu[middle], dk_mu[middle], k_mu1[middle], dk_mu1[middle] = values
    if bool(torch.any(large).item()):
        k_mu_l, dk_mu_l = _large_argument_one_order_with_order_derivative(
            z[large], mu, tolerance
        )
        k_mu1_l, dk_mu1_l = _large_argument_one_order_with_order_derivative(
            z[large], mu + 1.0, tolerance
        )
        k_mu[large], dk_mu[large] = k_mu_l, dk_mu_l
        k_mu1[large], dk_mu1[large] = k_mu1_l, dk_mu1_l
    return k_mu, dk_mu, k_mu1, dk_mu1


def _forward_order_recurrence_aux(
    k_mu: torch.Tensor,
    dk_mu: torch.Tensor,
    k_mu1: torch.Tensor,
    dk_mu1: torch.Tensor,
    z: torch.Tensor,
    mu: torch.Tensor,
    integer_order: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return log Kve, Kve_(nu-1)/Kve_nu, and d log Kve/dnu."""

    if integer_order == 0:
        return torch.log(k_mu), k_mu1 / k_mu - 2.0 * mu / z, dk_mu / k_mu

    ratio, ratio_derivative = _quotient_with_derivative(
        k_mu1, dk_mu1, k_mu, dk_mu
    )
    log_current = torch.log(k_mu1)
    dlog_current = dk_mu1 / k_mu1
    current_order = mu + 1.0
    for _ in range(integer_order - 1):
        next_ratio = 2.0 * current_order / z + 1.0 / ratio
        next_ratio_derivative = (
            2.0 / z - ratio_derivative / ratio / ratio
        )
        log_current = log_current + torch.log(next_ratio)
        dlog_current = dlog_current + next_ratio_derivative / next_ratio
        ratio, ratio_derivative = next_ratio, next_ratio_derivative
        current_order = current_order + 1.0

    return log_current, 1.0 / ratio, dlog_current


def _log_scaled_bessel_k_recurrence_value(
    nu: torch.Tensor,
    z: torch.Tensor,
) -> torch.Tensor:
    """Return log(exp(z) K_nu(z)) without computing order derivatives."""

    if bool(torch.any(z <= 0.0).item()):
        raise ValueError("z must be positive")

    tolerance = max(torch.finfo(z.dtype).eps / 2.0, 1.0e-15)
    integer_order, mu = _reduced_order(nu)
    z_flat = z.reshape(-1)
    k_mu, k_mu1 = _reduced_order_start(z_flat, mu, tolerance)
    if integer_order == 0:
        log_kve = torch.log(k_mu)
    else:
        ratio = k_mu1 / k_mu
        log_kve = torch.log(k_mu1)
        current_order = mu + 1.0
        for _ in range(integer_order - 1):
            ratio = 2.0 * current_order / z_flat + 1.0 / ratio
            log_kve = log_kve + torch.log(ratio)
            current_order = current_order + 1.0
    return log_kve.reshape(z.shape)


def _log_scaled_bessel_k_recurrence_aux(
    nu: torch.Tensor,
    z: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return scaled-K auxiliaries for one scalar order and positive z."""

    if bool(torch.any(z <= 0.0).item()):
        raise ValueError("z must be positive")
    if not _order_is_stable_for_recurrence(nu):
        raise ValueError(
            "nu is too close to a reduced half-integer for the recurrence"
        )

    tolerance = max(torch.finfo(z.dtype).eps / 2.0, 1.0e-15)
    integer_order, mu = _reduced_order(nu)
    z_flat = z.reshape(-1)
    k_mu, dk_mu, k_mu1, dk_mu1 = (
        _reduced_order_start_with_order_derivative(z_flat, mu, tolerance)
    )
    if integer_order == 0:
        _, _, k_one_minus_mu, _ = (
            _reduced_order_start_with_order_derivative(
                z_flat, -mu, tolerance
            )
        )
        log_kve = torch.log(k_mu)
        previous_over_current = k_one_minus_mu / k_mu
        dlogk_dnu = dk_mu / k_mu
    else:
        log_kve, previous_over_current, dlogk_dnu = (
            _forward_order_recurrence_aux(
                k_mu,
                dk_mu,
                k_mu1,
                dk_mu1,
                z_flat,
                mu,
                integer_order,
            )
        )
    return (
        log_kve.reshape(z.shape),
        previous_over_current.reshape(z.shape),
        dlogk_dnu.reshape(z.shape),
    )


def _matern_correlation_squared_aux(
    q: torch.Tensor,
    nu: torch.Tensor,
) -> dict[str, torch.Tensor]:
    _require_supported_inputs(q, nu)

    out_shape = q.shape
    q_flat = q.reshape(-1)
    nu0 = nu.reshape(())
    rho = torch.ones_like(q_flat)
    drho_dq = torch.zeros_like(q_flat)
    drho_dnu = torch.zeros_like(q_flat)
    positive = q_flat > 0.0
    if not bool(torch.any(positive).item()):
        return {
            "rho": rho.reshape(out_shape),
            "drho_dq": drho_dq.reshape(out_shape),
            "drho_dnu": drho_dnu.reshape(out_shape),
        }

    q_positive = q_flat[positive]
    z = torch.sqrt(2.0 * nu0 * q_positive)
    log_kve, previous_over_current, dlogk_dnu = (
        _log_scaled_bessel_k_recurrence_aux(nu0, z)
    )
    log_rho = (
        (1.0 - nu0) * _LOG2
        - torch.lgamma(nu0)
        + nu0 * torch.log(z)
        - z
        + log_kve
    )
    rho_positive = torch.exp(log_rho)
    dlogrho_dz = -previous_over_current
    partial_dlogrho_dnu = (
        -_LOG2 - torch.digamma(nu0) + torch.log(z) + dlogk_dnu
    )

    rho[positive] = rho_positive
    drho_dq[positive] = rho_positive * dlogrho_dz * nu0 / z
    drho_dnu[positive] = rho_positive * (
        partial_dlogrho_dnu + dlogrho_dz * z / (2.0 * nu0)
    )
    return {
        "rho": rho.reshape(out_shape),
        "drho_dq": drho_dq.reshape(out_shape),
        "drho_dnu": drho_dnu.reshape(out_shape),
    }


def matern_correlation_from_squared_distance_recurrence_value(
    q: torch.Tensor,
    nu: torch.Tensor,
) -> torch.Tensor:
    """Evaluate the private value-only CPU-float64 scalar-order recurrence."""

    _require_supported_inputs(q, nu)
    if q.requires_grad or nu.requires_grad:
        raise ValueError("the value-only Matérn recurrence does not track gradients")

    out_shape = q.shape
    q_flat = q.reshape(-1)
    nu0 = nu.reshape(())
    rho = torch.ones_like(q_flat)
    positive = q_flat > 0.0
    if not bool(torch.any(positive).item()):
        return rho.reshape(out_shape)

    q_positive = q_flat[positive]
    z = torch.sqrt(2.0 * nu0 * q_positive)
    log_kve = _log_scaled_bessel_k_recurrence_value(nu0, z)
    log_rho = (
        (1.0 - nu0) * _LOG2
        - torch.lgamma(nu0)
        + nu0 * torch.log(z)
        - z
        + log_kve
    )
    rho[positive] = torch.exp(log_rho)
    return rho.reshape(out_shape)


class _MaternRecurrenceFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: torch.autograd.function.FunctionCtx,
        q: torch.Tensor,
        nu: torch.Tensor,
    ) -> torch.Tensor:
        aux = _matern_correlation_squared_aux(q, nu)
        ctx.q_shape = q.shape
        ctx.nu_shape = nu.shape
        ctx.save_for_backward(aux["drho_dq"], aux["drho_dnu"])
        return aux["rho"]

    @staticmethod
    def backward(
        ctx: torch.autograd.function.FunctionCtx,
        grad_output: torch.Tensor,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        drho_dq, drho_dnu = ctx.saved_tensors
        grad_q = grad_output * drho_dq if ctx.needs_input_grad[0] else None
        grad_nu = grad_output * drho_dnu if ctx.needs_input_grad[1] else None
        if grad_q is not None and grad_q.shape != ctx.q_shape:
            grad_q = grad_q.sum_to_size(ctx.q_shape)
        if grad_nu is not None and grad_nu.shape != ctx.nu_shape:
            grad_nu = grad_nu.sum_to_size(ctx.nu_shape)
        return grad_q, grad_nu


def matern_correlation_from_squared_distance_recurrence(
    q: torch.Tensor,
    nu: torch.Tensor,
) -> torch.Tensor:
    """Evaluate the private CPU-float64 scalar-order recurrence.

    The custom backward supplies first derivatives only. Callers must retain a
    different implementation when higher derivatives are required.
    """

    _require_supported_inputs(q, nu)
    if not _order_is_stable_for_recurrence(nu):
        raise ValueError(
            "nu is too close to a reduced half-integer for the recurrence"
        )
    return _MaternRecurrenceFunction.apply(q, nu)
