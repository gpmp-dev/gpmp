# gpmp/kernel/matern.py
# --------------------------------------------------------------
# Author: Emmanuel Vazquez <emmanuel.vazquez@centralesupelec.fr>
# Copyright (c) 2022-2026, CentraleSupelec
# License: GPLv3 (see LICENSE)
# --------------------------------------------------------------
from math import sqrt
import gpmp.num as gnp


def matern12_kernel(h):
    """Matérn 1/2 kernel.

    .. math::
        K(h) = \\exp(-2\\sqrt{1/2}\\,h)

    Parameters
    ----------
    h : array_like
        Scaled distances.

    Returns
    -------
    array_like
        Correlation values with the same backend as ``h``.
    """
    nu = 1.0 / 2.0
    c = 2.0 * sqrt(nu)
    return gnp.exp(-c * h)


def matern32_kernel(h):
    """Matérn 3/2 kernel.

    .. math::
        K(h) = (1 + 2\\sqrt{3/2}\\,h) \\exp(-2\\sqrt{3/2}\\,h)

    Parameters
    ----------
    h : array_like
        Scaled distances.

    Returns
    -------
    array_like
        Correlation values with the same backend as ``h``.
    """
    nu = 3.0 / 2.0
    c = 2.0 * sqrt(nu)
    t = c * h
    return (1.0 + t) * gnp.exp(-t)


def matern52_kernel(h):
    """Matérn 5/2 kernel.

    .. math::
        K(h) = \\left(1 + t + \\frac{t^2}{3}\\right)\\exp(-t),
        \\quad t = 2\\sqrt{5/2}\\,h

    Parameters
    ----------
    h : array_like
        Scaled distances.

    Returns
    -------
    array_like
        Correlation values with the same backend as ``h``.
    """
    nu = 5.0 / 2.0
    c = 2.0 * sqrt(nu)
    t = c * h
    return (1.0 + t + t**2 / 3.0) * gnp.exp(-t)


def maternp_kernel(p: int, h):
    """Matérn kernel with half-integer regularity :math:`\\nu = p + 1/2`.

    Using the half-integer simplification from Watson (1922) and
    Abramowitz and Stegun:

    .. math::
        K(h) = \\exp(-2\\sqrt{\\nu}\\,h)\\,
               \\frac{\\Gamma(p+1)}{\\Gamma(2p+1)}
               \\sum_{i=0}^{p} \\frac{(p+i)!}{i!(p-i)!}\\,(4\\sqrt{\\nu}h)^{\\,p-i}

    Parameters
    ----------
    p : int
        Nonnegative integer with :math:`\\nu = p+1/2`.
    h : array_like
        Scaled distances.

    Returns
    -------
    array_like
        Correlation values with the same backend as ``h``.
    """
    gln = gnp.compute_gammaln(p)  # expects integer table access
    h = gnp.inftobigf(h)
    c = 2.0 * sqrt(p + 0.5)
    twoch = 2.0 * c * h
    polynomial = gnp.ones(h.shape)
    for i in range(p):
        exp_log_combination = gnp.exp(
            gln[p + 1] - gln[2 * p + 1] + gln[p + i + 1] - gln[i + 1] - gln[p - i + 1]
        )
        polynomial += exp_log_combination * (twoch ** (p - i))
    return gnp.exp(-c * h) * polynomial


def maternp_covariance_ii_or_tt(x, p, param, pairwise=False):
    """Covariance between observations or predictands at x.

    .. math::
        K_{ij} = \\sigma^2 K(h_{ij}) + \\epsilon \\delta_{ij}

    Parameters
    ----------
    x : array_like, shape (n, d)
    p : int
        Half-integer regularity :math:`\\nu = p + 1/2`.
    param : array_like, shape (1 + d,)
        ``[log(sigma2), -log(rho_0), ..., -log(rho_{d-1})]``.
    pairwise : bool
        If True, return the diagonal vector. If False, return the full
        covariance matrix.

    Returns
    -------
    array_like
        (n,n) matrix or (n,) vector if pairwise.
    """
    sigma2 = gnp.exp(param[0])
    loginvrho = param[1:]

    nugget = 10.0 * sigma2 * gnp.finfo(gnp.float64).eps
    if pairwise:
        return sigma2 * gnp.ones((x.shape[0],))
    K = gnp.scaled_distance(loginvrho, x, x)
    return sigma2 * maternp_kernel(p, K) + nugget * gnp.eye(K.shape[0])


def maternp_covariance_it(x, y, p, param, pairwise=False):
    """Cross-covariance between observations x and prediction points y.

    Parameters
    ----------
    x : array_like, shape (nx, d)
    y : array_like, shape (ny, d)
    p : int
    param : array_like, shape (1 + d,)
        ``[log(sigma2), -log(rho_0), ..., -log(rho_{d-1})]``.
    pairwise : bool
        If True, return elementwise covariances ``k(x_i, y_i)``. If False,
        return the full cross-covariance matrix.

    Returns
    -------
    array_like
        (nx,ny) matrix or (n,) vector if pairwise.
    """
    sigma2 = gnp.exp(param[0])
    loginvrho = param[1:]
    if pairwise:
        D = gnp.scaled_distance_elementwise(loginvrho, x, y)
    else:
        D = gnp.scaled_distance(loginvrho, x, y)
    return sigma2 * maternp_kernel(p, D)


def maternp_covariance(x, y, p, param, pairwise=False):
    """Matérn covariance (:math:`\\nu = p+1/2`). Wrapper.

    Parameters
    ----------
    x : array_like, shape (nx, d)
    y : array_like or None
    p : int
    param : array_like, shape (1 + d,)
    pairwise : bool

    Returns
    -------
    array_like
    """
    if y is x or y is None:
        return maternp_covariance_ii_or_tt(x, p, param, pairwise)
    return maternp_covariance_it(x, y, p, param, pairwise)


def matern_kernel(
    nu,
    h,
    *,
    nodes: int = gnp.DEFAULT_QUADRATURE_NODES,
    t_max: float = 20.0,
    large_nu_method: str = gnp.LARGE_NU_METHOD_AUTO,
):
    """Matérn kernel with continuous regularity ``nu``.

    ``h`` follows the same scaled-distance convention as ``maternp_kernel``.
    Internally, the continuous Matérn primitive uses the standard
    ``sqrt(2 * nu) * r`` parameterization, so the squared distance is multiplied
    by two for compatibility with the existing GPmp half-integer kernels.

    Parameters
    ----------
    nu : scalar or array_like
        Positive Matérn regularity parameter.
    h : scalar or array_like
        Scaled distance.
    nodes : int, optional
        Base number of quadrature nodes used by the Torch backend. The NumPy
        backend accepts this argument for API consistency and uses SciPy.
    t_max : float, optional
        Base upper integration limit for adaptive Torch quadrature.
    large_nu_method : str, optional
        Numerical evaluation policy. With the Torch backend, the default
        ``"auto"`` uses a size-calibrated recurrence for eligible CPU float64
        value and first-derivative evaluations with scalar ``nu < 70``, a
        uniform expansion for scalar ``nu >= 70``, and quadrature or exact
        formulas otherwise. The NumPy backend uses SciPy. Use ``"quadrature"``
        to force Torch quadrature. Explicit ``"uniform_asymptotic"`` is
        Torch-only and requires scalar ``nu >= 70``.

    Returns
    -------
    scalar or array_like
        Matérn correlation values.
    """
    scalar_input = gnp.isscalar(h)
    if not scalar_input:
        h = gnp.asarray(h)
    q = 2.0 * h * h
    K = gnp.matern_correlation_from_squared_distance(
        q,
        nu,
        nodes=nodes,
        t_max=t_max,
        large_nu_method=large_nu_method,
    )
    if scalar_input and getattr(K, "shape", None) == ():
        return K[()]
    return K


def matern_covariance_ii_or_tt(
    x,
    param,
    pairwise=False,
    *,
    nodes: int = gnp.DEFAULT_QUADRATURE_NODES,
    t_max: float = 20.0,
    large_nu_method: str = gnp.LARGE_NU_METHOD_AUTO,
):
    """Self-covariance for the continuous-``nu`` Matérn kernel.

    Parameters
    ----------
    x : array_like, shape (n, d)
        Observation or prediction points.
    param : array_like, shape (d + 2,)
        Covariance parameters
        ``[log(sigma2), log(nu), -log(rho_0), ..., -log(rho_{d-1})]``.
    pairwise : bool, optional
        If True, return the vector of pointwise variances. If False, return
        the full covariance matrix.
    nodes : int, optional
        Base number of quadrature nodes used by the Torch backend. The NumPy
        backend accepts this argument for API consistency and uses SciPy.
    t_max : float, optional
        Base upper integration limit for adaptive Torch quadrature.
    large_nu_method : str, optional
        Large-order policy. See :func:`matern_covariance`.

    Returns
    -------
    array_like
        Covariance matrix of shape ``(n, n)`` or variance vector of shape
        ``(n,)`` when ``pairwise`` is True.
    """
    sigma2 = gnp.exp(param[0])
    nu = gnp.exp(param[1])
    loginvrho = param[2:]
    nugget = 10.0 * sigma2 * gnp.finfo(gnp.float64).eps
    if pairwise:
        return sigma2 * gnp.ones((x.shape[0],))
    q = gnp.scaled_squared_distance(loginvrho, x, x, zero_diagonal=True)
    upper_mask = gnp.triu(gnp.ones_like(q), 1) != 0
    upper_values = gnp.matern_correlation_from_squared_distance(
        2.0 * q[upper_mask],
        nu,
        nodes=nodes,
        t_max=t_max,
        large_nu_method=large_nu_method,
    )
    upper = gnp.zeros_like(q)
    upper[upper_mask] = upper_values
    identity = gnp.diag(gnp.ones_like(gnp.diag(q)))
    K = upper + gnp.transpose(upper, 0, 1) + identity
    return sigma2 * K + nugget * identity


def matern_covariance_it(
    x,
    y,
    param,
    pairwise=False,
    *,
    nodes: int = gnp.DEFAULT_QUADRATURE_NODES,
    t_max: float = 20.0,
    large_nu_method: str = gnp.LARGE_NU_METHOD_AUTO,
):
    """Cross-covariance for the continuous-``nu`` Matérn kernel.

    Parameters
    ----------
    x : array_like, shape (nx, d)
        First set of points.
    y : array_like, shape (ny, d)
        Second set of points.
    param : array_like, shape (d + 2,)
        Covariance parameters
        ``[log(sigma2), log(nu), -log(rho_0), ..., -log(rho_{d-1})]``.
    pairwise : bool, optional
        If True, return the vector with entries ``k(x_i, y_i)``. If False,
        return the full cross-covariance matrix.
    nodes : int, optional
        Base number of quadrature nodes used by the Torch backend. The NumPy
        backend accepts this argument for API consistency and uses SciPy.
    t_max : float, optional
        Base upper integration limit for adaptive Torch quadrature.
    large_nu_method : str, optional
        Large-order policy. See :func:`matern_covariance`.

    Returns
    -------
    array_like
        Cross-covariance matrix of shape ``(nx, ny)`` or vector of shape
        ``(nx,)`` when ``pairwise`` is True.
    """
    sigma2 = gnp.exp(param[0])
    nu = gnp.exp(param[1])
    loginvrho = param[2:]
    if pairwise:
        q = gnp.scaled_squared_distance_elementwise(loginvrho, x, y)
    else:
        q = gnp.scaled_squared_distance(loginvrho, x, y)
    K = gnp.matern_correlation_from_squared_distance(
        2.0 * q,
        nu,
        nodes=nodes,
        t_max=t_max,
        large_nu_method=large_nu_method,
    )
    return sigma2 * K


def matern_covariance(
    x,
    y,
    param,
    pairwise=False,
    *,
    nodes: int = gnp.DEFAULT_QUADRATURE_NODES,
    t_max: float = 20.0,
    large_nu_method: str = gnp.LARGE_NU_METHOD_AUTO,
):
    """Matérn covariance with continuous regularity.

    ``param`` follows the convention
    ``[log(sigma2), log(nu), -log(rho_0), ..., -log(rho_{d-1})]``.

    Parameters
    ----------
    x : array_like, shape (nx, d)
        First set of points.
    y : array_like or None
        Second set of points. If ``y`` is ``None`` or ``y is x``, the
        self-covariance of ``x`` is returned.
    param : array_like, shape (d + 2,)
        Covariance parameters
        ``[log(sigma2), log(nu), -log(rho_0), ..., -log(rho_{d-1})]``.
    pairwise : bool, optional
        If True, return elementwise covariances. If False, return a full
        covariance matrix.
    nodes : int, optional
        Base number of quadrature nodes used by the Torch backend. The NumPy
        backend accepts this argument for API consistency and uses SciPy.
    t_max : float, optional
        Base upper integration limit for adaptive Torch quadrature.
    large_nu_method : str, optional
        Numerical evaluation policy. With the Torch backend, the default
        ``"auto"`` uses a size-calibrated recurrence for eligible CPU float64
        value and first-derivative evaluations with scalar ``nu < 70``, a
        uniform expansion for scalar ``nu >= 70``, and quadrature or exact
        formulas otherwise. The NumPy backend uses SciPy. Use ``"quadrature"``
        to force Torch quadrature. Explicit ``"uniform_asymptotic"`` is
        Torch-only and requires scalar ``nu >= 70``.

    Returns
    -------
    array_like
        Covariance matrix or vector, depending on ``pairwise``.

    Notes
    -----
    ``"quadrature"`` is the Torch reference path used to validate the
    automatic large-order branch.
    """
    if y is x or y is None:
        return matern_covariance_ii_or_tt(
            x,
            param,
            pairwise,
            nodes=nodes,
            t_max=t_max,
            large_nu_method=large_nu_method,
        )
    return matern_covariance_it(
        x,
        y,
        param,
        pairwise,
        nodes=nodes,
        t_max=t_max,
        large_nu_method=large_nu_method,
    )
