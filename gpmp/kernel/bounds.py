# gpmp/kernel/bounds.py
# --------------------------------------------------------------
# Author: Emmanuel Vazquez <emmanuel.vazquez@centralesupelec.fr>
# Copyright (c) 2022-2026, CentraleSupelec
# License: GPLv3 (see LICENSE)
# --------------------------------------------------------------
"""
Empirical bounds for covariance-parameter selection.
"""
import gpmp.num as gnp

def _minimum_nonzero_gap_distance_1d(xj):
    """Smallest positive spacing among points in 1D (inf if none)."""
    xj = xj.reshape(-1)
    if xj.shape[0] < 2:
        return gnp.inf
    xs = gnp.sort(xj)
    diffs = gnp.diff(xs)
    diffs = diffs[diffs > 0.0]
    return gnp.min(diffs) if diffs.shape[0] > 0 else gnp.inf

def empirical_bounds_factory(
    xi, zi, *, mean_paramlength=0, var_lower_factor=2.0, var_upper_factor=10.0, length_lower_factor=2.0
):
    """Build empirical optimizer bounds.

    The returned bounds follow the parameter vector
    ``[mean..., log(sigma2), -log(rho_0), ..., -log(rho_{d-1})]``.

    Parameters
    ----------
    xi : array_like, shape (n, d)
        Observation points.
    zi : array_like, shape (n,) or (n, 1)
        Observations.
    mean_paramlength : int, default=0
        Number of leading mean-parameter entries.
    var_lower_factor : float, default=2.0
        Multiplicative lower factor applied to the empirical variance.
    var_upper_factor : float, default=10.0
        Multiplicative upper factor applied to the empirical variance.
    length_lower_factor : float, default=2.0
        Multiplicative factor applied to the smallest nonzero coordinate gap
        when building the upper bound on ``-log(rho_j)``.

    Returns
    -------
    array_like, shape (mean_paramlength + d + 1, 2)
        Lower and upper optimizer bounds.
    """
    xi = gnp.asarray(xi)
    zi = gnp.asarray(zi).reshape(-1)
    _n, d = xi.shape
    neg_inf, pos_inf = -gnp.inf, gnp.inf
    bounds = []
    for _ in range(int(mean_paramlength)):
        bounds.append((neg_inf, pos_inf))
    emp_var = gnp.var(zi)
    bounds.append((gnp.log(var_lower_factor * emp_var), gnp.log(var_upper_factor * emp_var)))
    for j in range(d):
        min_gap = _minimum_nonzero_gap_distance_1d(xi[:, j])
        if gnp.isfinite(min_gap):
            rho_lower = length_lower_factor * min_gap
            bounds.append((neg_inf, -gnp.log(rho_lower)))
        else:
            bounds.append((neg_inf, pos_inf))
    return gnp.asarray(bounds, dtype=float)
