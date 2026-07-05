# gpmp/kernel/initialization.py
# --------------------------------------------------------------
# Author: Emmanuel Vazquez <emmanuel.vazquez@centralesupelec.fr>
# Copyright (c) 2022-2026, CentraleSupelec
# License: GPLv3 (see LICENSE)
# --------------------------------------------------------------
"""Initialization procedures for GP covariance parameters."""

import gpmp.num as gnp
from .utils import prepare_data

MATERN_INITIAL_NU_MAX_EFFECTIVE_DIMENSION = 20


def _dataloader_x_delta(dataloader):
    dataset = dataloader.dataset
    return dataset._reduce_max("x") - dataset._reduce_min("x")


def _covparam_from_sigma2_and_rho(sigma2, rho):
    return gnp.concatenate(
        (gnp.asarray(gnp.log(sigma2)).reshape(1), -gnp.log(rho))
    )


def _covparam_from_sigma2_nu_and_rho(sigma2, nu, rho):
    return gnp.concatenate(
        (
            gnp.asarray(gnp.log(sigma2)).reshape(1),
            gnp.asarray(gnp.log(nu)).reshape(1),
            -gnp.log(rho),
        )
    )


def _compute_covparam_initial_guess(
    model, xi=None, zi=None, dataloader=None, covparam_initial_guess=None
):
    if covparam_initial_guess is None:
        covparam_initial_guess = anisotropic_parameters_initial_guess
    return covparam_initial_guess(model, xi, zi, dataloader)


def _anisotropic_rho_from_data(xi, d, source, dataloader):
    if source == "arrays":
        delta = gnp.max(xi, axis=0) - gnp.min(xi, axis=0)
    elif source == "dataloader":
        delta = _dataloader_x_delta(dataloader)
    else:
        raise ValueError(f"Unknown data source: {source!r}.")
    if bool(gnp.to_np(gnp.any(delta <= 0.0))):
        raise ValueError(
            "Observation points must have positive range in every coordinate."
        )
    return gnp.exp(gnp.gammaln(d / 2 + 1) / d) / (gnp.pi**0.5) * delta


def _initial_matern_nu(d):
    # For quasi-uniform points, h is of order n**(-1 / d).
    # The native-space Matérn interpolation rate is O(h**nu), hence
    # O(n**(-nu / d)). Choose nu from an effective dimension so that this
    # rate is n**(-1/2), but cap that effective dimension in high dimension.
    d_eff = min(int(d), MATERN_INITIAL_NU_MAX_EFFECTIVE_DIMENSION)
    nu = 0.5 * d_eff
    return 0.5 * round(2.0 * nu)


def anisotropic_parameters_initial_guess_zero_mean(
    model, xi=None, zi=None, dataloader=None
):
    r"""Anisotropic initialization with zero mean.

    Parameters
    ----------
    model : gpmp.core.Model
        Model used to evaluate the covariance norm.
    xi : array_like, optional
        Observation points.
    zi : array_like, optional
        Observations.
    dataloader : object, optional
        Dataloader used instead of ``xi`` and ``zi``.

    Returns
    -------
    covparam0 : array_like, shape (d + 1,)
        Initial covariance parameter vector
        ``[log(sigma2), -log(rho_0), ..., -log(rho_{d-1})]``.

    Notes
    -----
    Let ``delta_j`` be the range of the observation points in coordinate
    ``j``. The initial lengthscales are

    .. math::

        \rho_j = c_d \, \delta_j,
        \qquad
        c_d = \frac{\Gamma(d/2 + 1)^{1/d}}{\sqrt{\pi}}.

    This constant is chosen from the volume of the Euclidean unit ball. If
    ``B_d(rho)`` is the ellipsoid with semi-axes ``rho_j``, then

    .. math::

        |B_d(\rho)|
        = \frac{\pi^{d/2}}{\Gamma(d/2 + 1)} \prod_{j=1}^d \rho_j
        = \prod_{j=1}^d \delta_j.

    Thus the initial anisotropic correlation ellipsoid has the same volume
    as the axis-aligned bounding box of the observation points.
    """
    xi_, zi_, _n, d, source = prepare_data(xi, zi, dataloader)
    rho = _anisotropic_rho_from_data(xi_, d, source, dataloader)
    covparam = gnp.concatenate((gnp.array([gnp.log(1.0)]), -gnp.log(rho)))

    def sigma2_GLS_fn(x, z):
        return model.norm_k_sqrd_with_zero_mean(x, z, covparam) / x.shape[0]

    if source == "arrays":
        sigma2_GLS = sigma2_GLS_fn(xi_, zi_)
    elif source == "dataloader":
        sigma2_GLS = dataloader.reduce_mean(sigma2_GLS_fn)
    else:
        raise ValueError(f"Unknown data source: {source!r}.")
    return _covparam_from_sigma2_and_rho(sigma2_GLS, rho)


def anisotropic_parameters_initial_guess_constant_mean(
    model, xi=None, zi=None, dataloader=None
):
    r"""Anisotropic initialization with parameterized constant mean.

    Parameters
    ----------
    model : gpmp.core.Model
        Model used to evaluate covariance inverses.
    xi : array_like, optional
        Observation points.
    zi : array_like, optional
        Observations.
    dataloader : object, optional
        Dataloader used instead of ``xi`` and ``zi``.

    Returns
    -------
    meanparam0 : array_like, shape (1,)
        Initial constant mean parameter.
    covparam0 : array_like, shape (d + 1,)
        Initial covariance parameter vector
        ``[log(sigma2), -log(rho_0), ..., -log(rho_{d-1})]``.

    Notes
    -----
    Let ``delta_j`` be the range of the observation points in coordinate
    ``j``. The initial lengthscales are

    .. math::

        \rho_j = c_d \, \delta_j,
        \qquad
        c_d = \frac{\Gamma(d/2 + 1)^{1/d}}{\sqrt{\pi}}.

    This constant is chosen from the volume of the Euclidean unit ball. If
    ``B_d(rho)`` is the ellipsoid with semi-axes ``rho_j``, then

    .. math::

        |B_d(\rho)|
        = \frac{\pi^{d/2}}{\Gamma(d/2 + 1)} \prod_{j=1}^d \rho_j
        = \prod_{j=1}^d \delta_j.

    Thus the initial anisotropic correlation ellipsoid has the same volume
    as the axis-aligned bounding box of the observation points.
    """
    xi_, zi_, n, d, source = prepare_data(xi, zi, dataloader)
    rho = _anisotropic_rho_from_data(xi_, d, source, dataloader)
    covparam = gnp.concatenate((gnp.array([gnp.log(1.0)]), -gnp.log(rho)))
    if source == "arrays":
        zTKinvz, Kinv1, Kinvz = model.k_inverses(xi_, zi_, covparam)
        mean_GLS = gnp.sum(Kinvz) / gnp.sum(Kinv1)
        sigma2_GLS = (1.0 / n) * zTKinvz
    elif source == "dataloader":
        def per_batch_gls(x, z):
            zTKinvz, Kinv1, Kinvz = model.k_inverses(x, z, covparam)
            return gnp.stack(
                [
                    gnp.asarray(gnp.sum(Kinvz)).reshape(()) / x.shape[0],
                    gnp.asarray(gnp.sum(Kinv1)).reshape(()) / x.shape[0],
                    gnp.asarray(zTKinvz).reshape(()) / x.shape[0],
                ],
                axis=-1,
            )

        gls_stats = dataloader.reduce_mean(per_batch_gls)
        mean_GLS = gls_stats[0] / gls_stats[1]
        sigma2_GLS = gls_stats[2]
    else:
        raise ValueError(f"Unknown data source: {source!r}.")
    return gnp.asarray(mean_GLS).reshape(1), _covparam_from_sigma2_and_rho(
        sigma2_GLS, rho
    )


def anisotropic_parameters_initial_guess(model, xi=None, zi=None, dataloader=None):
    r"""Anisotropic covariance initialization for zero-mean models or REML-type criteria.

    Parameters
    ----------
    model : gpmp.core.Model
        Model used to evaluate the covariance norm.
    xi : array_like, optional
        Observation points.
    zi : array_like, optional
        Observations.
    dataloader : object, optional
        Dataloader used instead of ``xi`` and ``zi``.

    Returns
    -------
    covparam0 : array_like, shape (d + 1,)
        Initial covariance parameter vector
        ``[log(sigma2), -log(rho_0), ..., -log(rho_{d-1})]``.

    Notes
    -----
    Let ``delta_j`` be the range of the observation points in coordinate
    ``j``. The initial lengthscales are

    .. math::

        \rho_j = c_d \, \delta_j,
        \qquad
        c_d = \frac{\Gamma(d/2 + 1)^{1/d}}{\sqrt{\pi}}.

    This constant is chosen from the volume of the Euclidean unit ball. If
    ``B_d(rho)`` is the ellipsoid with semi-axes ``rho_j``, then

    .. math::

        |B_d(\rho)|
        = \frac{\pi^{d/2}}{\Gamma(d/2 + 1)} \prod_{j=1}^d \rho_j
        = \prod_{j=1}^d \delta_j.

    Thus the initial anisotropic correlation ellipsoid has the same volume
    as the axis-aligned bounding box of the observation points.
    """
    xi_, zi_, n, d, source = prepare_data(xi, zi, dataloader)
    rho = _anisotropic_rho_from_data(xi_, d, source, dataloader)
    covparam = gnp.concatenate((gnp.array([gnp.log(1.0)]), -gnp.log(rho)))
    if source == "arrays":
        sigma2_GLS = (1.0 / n) * model.norm_k_sqrd(xi_, zi_, covparam)
    elif source == "dataloader":
        def per_batch_sigma2(x, z):
            return model.norm_k_sqrd(x, z, covparam) / x.shape[0]

        sigma2_GLS = dataloader.reduce_mean(per_batch_sigma2)
    else:
        raise ValueError(f"Unknown data source: {source!r}.")
    return _covparam_from_sigma2_and_rho(sigma2_GLS, rho)


def anisotropic_parameters_initial_guess_matern_constant_mean(
    model, xi=None, zi=None, dataloader=None
):
    r"""Anisotropic initialization for continuous-Matérn covariance.

    Parameters
    ----------
    model : gpmp.core.Model
        Model using a continuous-Matérn covariance parameterized by
        ``[log(sigma2), log(nu), -log(rho_0), ..., -log(rho_{d-1})]``.
    xi : array_like, optional
        Observation points.
    zi : array_like, optional
        Observations.
    dataloader : object, optional
        Dataloader used instead of ``xi`` and ``zi``.

    Returns
    -------
    meanparam0 : array_like, shape (1,)
        Initial constant mean parameter.
    covparam0 : array_like, shape (d + 2,)
        Initial covariance parameter vector.

    Notes
    -----
    Let ``delta_j`` be the range of the observation points in coordinate
    ``j``. The initial lengthscales are

    .. math::

        \rho_j = c_d \, \delta_j,
        \qquad
        c_d = \frac{\Gamma(d/2 + 1)^{1/d}}{\sqrt{\pi}}.

    This makes the volume of the anisotropic ellipsoid with semi-axes
    ``rho_j`` equal to the volume of the axis-aligned bounding box of the
    observation points.

    The initial regularity is ``nu0 = d_eff / 2``, rounded to the nearest
    half-integer value, where ``d_eff = min(d, 20)``. For quasi-uniform
    points, ``h`` is of order ``n**(-1 / d)`` and the native-space Matérn
    interpolation rate is ``O(h**nu)``, hence ``O(n**(-nu / d))``. This
    choice targets the rate ``n**(-1/2)`` up to the maximum effective
    dimension.
    """
    xi_, zi_, n, d, source = prepare_data(xi, zi, dataloader)
    rho = _anisotropic_rho_from_data(xi_, d, source, dataloader)
    nu = _initial_matern_nu(d)
    covparam = _covparam_from_sigma2_nu_and_rho(1.0, nu, rho)
    if source == "arrays":
        zTKinvz, Kinv1, Kinvz = model.k_inverses(xi_, zi_, covparam)
        mean_GLS = gnp.sum(Kinvz) / gnp.sum(Kinv1)
        sigma2_GLS = (1.0 / n) * zTKinvz
    elif source == "dataloader":
        def per_batch_gls(x, z):
            zTKinvz, Kinv1, Kinvz = model.k_inverses(x, z, covparam)
            return gnp.stack(
                [
                    gnp.asarray(gnp.sum(Kinvz)).reshape(()) / x.shape[0],
                    gnp.asarray(gnp.sum(Kinv1)).reshape(()) / x.shape[0],
                    gnp.asarray(zTKinvz).reshape(()) / x.shape[0],
                ],
                axis=-1,
            )

        gls_stats = dataloader.reduce_mean(per_batch_gls)
        mean_GLS = gls_stats[0] / gls_stats[1]
        sigma2_GLS = gls_stats[2]
    else:
        raise ValueError(f"Unknown data source: {source!r}.")
    return gnp.asarray(mean_GLS).reshape(1), _covparam_from_sigma2_nu_and_rho(
        sigma2_GLS, nu, rho
    )


def anisotropic_parameters_initial_guess_matern(
    model, xi=None, zi=None, dataloader=None
):
    r"""Anisotropic initialization for continuous-Matérn covariance.

    Parameters
    ----------
    model : gpmp.core.Model
        Model using a continuous-Matérn covariance parameterized by
        ``[log(sigma2), log(nu), -log(rho_0), ..., -log(rho_{d-1})]``.
    xi : array_like, optional
        Observation points.
    zi : array_like, optional
        Observations.
    dataloader : object, optional
        Dataloader used instead of ``xi`` and ``zi``.

    Returns
    -------
    covparam0 : array_like, shape (d + 2,)
        Initial covariance parameter vector.

    Notes
    -----
    Let ``delta_j`` be the range of the observation points in coordinate
    ``j``. The initial lengthscales are

    .. math::

        \rho_j = c_d \, \delta_j,
        \qquad
        c_d = \frac{\Gamma(d/2 + 1)^{1/d}}{\sqrt{\pi}}.

    This makes the volume of the anisotropic ellipsoid with semi-axes
    ``rho_j`` equal to the volume of the axis-aligned bounding box of the
    observation points.

    The initial regularity is ``nu0 = d_eff / 2``, rounded to the nearest
    half-integer value, where ``d_eff = min(d, 20)``. For quasi-uniform
    points, ``h`` is of order ``n**(-1 / d)`` and the native-space Matérn
    interpolation rate is ``O(h**nu)``, hence ``O(n**(-nu / d))``. This
    choice targets the rate ``n**(-1/2)`` up to the maximum effective
    dimension.
    """
    xi_, zi_, n, d, source = prepare_data(xi, zi, dataloader)
    rho = _anisotropic_rho_from_data(xi_, d, source, dataloader)
    nu = _initial_matern_nu(d)
    covparam = _covparam_from_sigma2_nu_and_rho(1.0, nu, rho)
    if source == "arrays":
        sigma2_GLS = (1.0 / n) * model.norm_k_sqrd(xi_, zi_, covparam)
    elif source == "dataloader":
        def per_batch_sigma2(x, z):
            return model.norm_k_sqrd(x, z, covparam) / x.shape[0]

        sigma2_GLS = dataloader.reduce_mean(per_batch_sigma2)
    else:
        raise ValueError(f"Unknown data source: {source!r}.")
    return _covparam_from_sigma2_nu_and_rho(sigma2_GLS, nu, rho)
