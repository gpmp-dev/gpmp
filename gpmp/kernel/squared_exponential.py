# gpmp/kernel/squared_exponential.py
# --------------------------------------------------------------
# Author: Emmanuel Vazquez <emmanuel.vazquez@centralesupelec.fr>
# Copyright (c) 2022-2026, CentraleSupelec
# License: GPLv3 (see LICENSE)
# --------------------------------------------------------------
"""Squared-exponential correlation and covariance functions."""

import gpmp.num as gnp


def squared_exponential_kernel(h):
    """Squared-exponential kernel.

    .. math::
        k(h) = \\exp(-h^2)

    The argument ``h`` is the scaled distance used by the GPmp Matérn kernels.
    With this convention the squared-exponential kernel is the limiting case
    of the continuous-regularity Matérn kernel.  GPmp therefore uses
    ``exp(-h**2)``, not the alternative ``exp(-0.5 * h**2)`` convention.

    Parameters
    ----------
    h : array_like
        Scaled distances between points.

    Returns
    -------
    array_like
        Correlation values with the same backend as ``h``.
    """
    return gnp.exp(-(h**2))


def squared_exponential_covariance_ii_or_tt(x, param, pairwise=False):
    """Self-covariance for the anisotropic squared-exponential kernel.

    Parameters
    ----------
    x : array_like, shape (n, d)
        Observation or prediction points.
    param : array_like, shape (d + 1,)
        Covariance parameters
        ``[log(sigma2), -log(rho_0), ..., -log(rho_{d-1})]``.
    pairwise : bool, optional
        If True, return the vector of pointwise variances. If False, return
        the full covariance matrix.

    Returns
    -------
    array_like
        Covariance matrix of shape ``(n, n)`` or variance vector of shape
        ``(n,)`` when ``pairwise`` is True.
    """
    sigma2 = gnp.exp(param[0])
    loginvrho = param[1:]
    nugget = 10.0 * sigma2 * gnp.finfo(gnp.float64).eps
    if pairwise:
        return sigma2 * gnp.ones((x.shape[0],))
    q = gnp.scaled_squared_distance(loginvrho, x, x, zero_diagonal=True)
    return sigma2 * gnp.exp(-q) + nugget * gnp.eye(q.shape[0])


def squared_exponential_covariance_it(x, y, param, pairwise=False):
    """Cross-covariance for the anisotropic squared-exponential kernel.

    Parameters
    ----------
    x : array_like, shape (nx, d)
        First set of points.
    y : array_like, shape (ny, d)
        Second set of points.
    param : array_like, shape (d + 1,)
        Covariance parameters
        ``[log(sigma2), -log(rho_0), ..., -log(rho_{d-1})]``.
    pairwise : bool, optional
        If True, return the vector with entries ``k(x_i, y_i)``. If False,
        return the full cross-covariance matrix.

    Returns
    -------
    array_like
        Cross-covariance matrix of shape ``(nx, ny)`` or vector of shape
        ``(nx,)`` when ``pairwise`` is True.
    """
    sigma2 = gnp.exp(param[0])
    loginvrho = param[1:]
    if pairwise:
        q = gnp.scaled_squared_distance_elementwise(loginvrho, x, y)
    else:
        q = gnp.scaled_squared_distance(loginvrho, x, y)
    return sigma2 * gnp.exp(-q)


def squared_exponential_covariance(x, y, param, pairwise=False):
    """Squared-exponential covariance.

    ``param`` follows the convention
    ``[log(sigma2), -log(rho_0), ..., -log(rho_{d-1})]``.
    The correlation term is ``exp(-q)``, where ``q`` is the scaled squared
    distance associated with this covariance-parameter convention.

    Parameters
    ----------
    x : array_like, shape (nx, d)
        First set of points.
    y : array_like or None
        Second set of points. If ``y`` is ``None`` or ``y is x``, the
        self-covariance of ``x`` is returned.
    param : array_like, shape (d + 1,)
        Covariance parameters
        ``[log(sigma2), -log(rho_0), ..., -log(rho_{d-1})]``.
    pairwise : bool, optional
        If True, return elementwise covariances. If False, return a full
        covariance matrix.

    Returns
    -------
    array_like
        Covariance matrix or vector, depending on ``pairwise``.
    """
    if y is x or y is None:
        return squared_exponential_covariance_ii_or_tt(x, param, pairwise)
    return squared_exponential_covariance_it(x, y, param, pairwise)
