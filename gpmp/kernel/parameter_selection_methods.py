# gpmp/kernel/parameter_selection_methods.py
# --------------------------------------------------------------
# Author: Emmanuel Vazquez <emmanuel.vazquez@centralesupelec.fr>
# Copyright (c) 2022-2026, CentraleSupelec
# License: GPLv3 (see LICENSE)
# --------------------------------------------------------------
"""
Named parameter-selection methods.

This module contains public selection functions for named covariance-parameter
conventions such as ``sigma2_rho`` and ``sigma2_nu_rho``. The generic criterion
construction and SciPy optimization machinery are in
``gpmp.kernel.parameter_selection``.
"""

import gpmp.num as gnp

from .initialization import (
    anisotropic_parameters_initial_guess,
    anisotropic_parameters_initial_guess_constant_mean,
    anisotropic_parameters_initial_guess_matern,
    anisotropic_parameters_initial_guess_matern_constant_mean,
)
from .parameter_selection import (
    negative_log_likelihood,
    negative_log_restricted_likelihood,
    select_parameters_with_criterion,
    update_parameters_with_criterion,
)
from .prior_defaults import resolve_prior_defaults_for_selection
from .prior_helpers import (
    resolve_covparam0_prior_and_init,
    resolve_covparam0_roles_for_update,
    resolve_logsigma2_logrho_prior_args,
)
from .priors import (
    neg_log_restricted_posterior_power_laws_prior,
    neg_log_restricted_posterior_logsigma2_prior,
    neg_log_restricted_posterior_logsigma2_and_logrho_prior,
)

# ------------------------------------------------------------------------
#
#                   named parameter-selection methods
#
# ------------------------------------------------------------------------


# ------------------ sigma2_rho: ML with constant mean ------------------
def select_parameters_sigma2_rho_constant_mean_with_ml(
    model,
    xi=None,
    zi=None,
    dataloader=None,
    meanparam0=None,
    covparam0=None,
    info=False,
    verbosity=0,
    *,
    bounds=None,
    bounds_auto=True,
    bounds_delta=10.0,
    method="SLSQP",
    method_options=None,
    param_initial_guess=None,
):
    """
    Select a constant mean and ``sigma2_rho`` covariance parameters with ML.

    The covariance parameter convention is
    ``[log(sigma2), -log(rho_0), ..., -log(rho_{d-1})]``.

    Parameters
    ----------
    model : gpmp.core.Model
        GP model instance with a parameterized constant mean
        (``model.meantype == "parameterized"``).
    xi, zi : array_like, optional
        Observation arrays.
    dataloader : iterable, optional
        Dataloader alternative to ``xi, zi``.
    meanparam0, covparam0 : array_like, optional
        Initial mean and covariance parameters in normalized space. If either
        is None, both are initialized with
        ``anisotropic_parameters_initial_guess_constant_mean`` and explicit
        values passed by the user are kept.
    info : bool, default=False
        If True, return optimization diagnostics.
    verbosity : int, default=0
        Verbosity level forwarded to generic criterion selection.
    bounds, bounds_auto, bounds_delta :
        Bounds configuration in normalized parameter space.
    method : {"SLSQP", "L-BFGS-B"}, default="SLSQP"
        Optimization method.
    method_options : dict, optional
        Extra options passed to SciPy ``minimize``.
    param_initial_guess : callable, optional
        Function used when ``meanparam0`` or ``covparam0`` is missing. It must
        have signature ``f(model, xi, zi, dataloader)`` and return
        ``(meanparam0, covparam0)``. If None,
        ``anisotropic_parameters_initial_guess_constant_mean`` is used.

    Returns
    -------
    model : gpmp.core.Model
        Updated model.
    info_ret : dict | None
        Diagnostics dictionary if ``info=True``, else None.
    """
    if getattr(model, "meantype", None) != "parameterized":
        raise ValueError(
            "select_parameters_sigma2_rho_constant_mean_with_ml requires a model with "
            "meantype='parameterized'."
        )

    if meanparam0 is None or covparam0 is None:
        if param_initial_guess is None:
            param_initial_guess = anisotropic_parameters_initial_guess_constant_mean
        meanparam0_guess, covparam0_guess = param_initial_guess(
            model, xi, zi, dataloader
        )
        if meanparam0 is None:
            meanparam0 = meanparam0_guess
        if covparam0 is None:
            covparam0 = covparam0_guess

    meanparam0 = gnp.asarray(meanparam0).reshape(-1)
    if int(meanparam0.shape[0]) != 1:
        raise ValueError("meanparam0 must contain exactly one constant-mean parameter.")
    covparam0 = gnp.asarray(covparam0).reshape(-1)

    return select_parameters_with_criterion(
        model,
        negative_log_likelihood,
        xi=xi,
        zi=zi,
        dataloader=dataloader,
        meanparam0=meanparam0,
        covparam0=covparam0,
        parameterized_mean=True,
        meanparam_len=1,
        info=info,
        verbosity=verbosity,
        bounds=bounds,
        bounds_auto=bounds_auto,
        bounds_delta=bounds_delta,
        method=method,
        method_options=method_options,
    )


def update_parameters_sigma2_rho_constant_mean_with_ml(
    model,
    xi=None,
    zi=None,
    dataloader=None,
    info=False,
    *,
    bounds=None,
    bounds_auto=True,
    bounds_delta=10.0,
    method="SLSQP",
    method_options=None,
    param_initial_guess=None,
):
    """
    Update a constant mean and ``sigma2_rho`` covariance parameters with ML.

    The current ``model.meanparam`` and ``model.covparam`` are used as
    optimizer initial values when available. Missing initial values are filled
    by ``select_parameters_sigma2_rho_constant_mean_with_ml`` using
    ``anisotropic_parameters_initial_guess_constant_mean``.

    Parameters
    ----------
    model : gpmp.core.Model
        GP model instance with a parameterized constant mean
        (``model.meantype == "parameterized"``).
    xi, zi : array_like, optional
        Observation arrays.
    dataloader : iterable, optional
        Dataloader alternative to ``xi, zi``.
    info : bool, default=False
        If True, return optimization diagnostics.
    bounds, bounds_auto, bounds_delta :
        Bounds configuration in normalized parameter space.
    method : {"SLSQP", "L-BFGS-B"}, default="SLSQP"
        Optimization method.
    method_options : dict, optional
        Extra options passed to SciPy ``minimize``.
    param_initial_guess : callable, optional
        Function used by ``select_parameters_sigma2_rho_constant_mean_with_ml`` if current
        model parameters are missing.

    Returns
    -------
    model : gpmp.core.Model
        Updated model.
    info_ret : dict | None
        Diagnostics dictionary if ``info=True``, else None.
    """
    return select_parameters_sigma2_rho_constant_mean_with_ml(
        model,
        xi=xi,
        zi=zi,
        dataloader=dataloader,
        meanparam0=model.meanparam,
        covparam0=model.covparam,
        info=info,
        verbosity=0,
        bounds=bounds,
        bounds_auto=bounds_auto,
        bounds_delta=bounds_delta,
        method=method,
        method_options=method_options,
        param_initial_guess=param_initial_guess,
    )


# ---------------- sigma2_nu_rho: ML with constant mean -----------------
def select_parameters_sigma2_nu_rho_constant_mean_with_ml(
    model,
    xi=None,
    zi=None,
    dataloader=None,
    meanparam0=None,
    covparam0=None,
    info=False,
    verbosity=0,
    *,
    bounds=None,
    bounds_auto=True,
    bounds_delta=10.0,
    method="SLSQP",
    method_options=None,
    param_initial_guess=None,
):
    """
    Select a constant mean and ``sigma2_nu_rho`` covariance parameters with ML.

    The covariance parameter convention is
    ``[log(sigma2), log(nu), -log(rho_0), ..., -log(rho_{d-1})]``. Missing
    initial values are computed with
    ``anisotropic_parameters_initial_guess_matern_constant_mean`` unless
    ``param_initial_guess`` is provided.

    Parameters
    ----------
    model : gpmp.core.Model
        GP model instance with a parameterized constant mean
        (``model.meantype == "parameterized"``).
    xi, zi : array_like, optional
        Observation arrays.
    dataloader : iterable, optional
        Dataloader alternative to ``xi, zi``.
    meanparam0, covparam0 : array_like, optional
        Initial mean and covariance parameters. If either is missing, the
        continuous-Matérn constant-mean initializer supplies the missing value.
    info : bool, default=False
        If True, return optimization diagnostics.
    verbosity : int, default=0
        Verbosity level forwarded to generic criterion selection.
    bounds, bounds_auto, bounds_delta :
        Bounds configuration in normalized parameter space.
    method : {"SLSQP", "L-BFGS-B"}, default="SLSQP"
        Optimization method.
    method_options : dict, optional
        Extra options passed to SciPy ``minimize``.
    param_initial_guess : callable, optional
        Function used to compute missing initial mean and covariance
        parameters. It must return ``(meanparam0, covparam0)``.

    Returns
    -------
    model : gpmp.core.Model
        Updated model.
    info_ret : dict | None
        Diagnostics dictionary if ``info=True``, else None.
    """
    if param_initial_guess is None:
        param_initial_guess = anisotropic_parameters_initial_guess_matern_constant_mean
    return select_parameters_sigma2_rho_constant_mean_with_ml(
        model,
        xi=xi,
        zi=zi,
        dataloader=dataloader,
        meanparam0=meanparam0,
        covparam0=covparam0,
        info=info,
        verbosity=verbosity,
        bounds=bounds,
        bounds_auto=bounds_auto,
        bounds_delta=bounds_delta,
        method=method,
        method_options=method_options,
        param_initial_guess=param_initial_guess,
    )


def update_parameters_sigma2_nu_rho_constant_mean_with_ml(
    model,
    xi=None,
    zi=None,
    dataloader=None,
    info=False,
    *,
    bounds=None,
    bounds_auto=True,
    bounds_delta=10.0,
    method="SLSQP",
    method_options=None,
    param_initial_guess=None,
):
    """
    Update a constant mean and ``sigma2_nu_rho`` covariance parameters with ML.

    Current ``model.meanparam`` and ``model.covparam`` are used as optimizer
    starts when available. Missing values are supplied by
    ``anisotropic_parameters_initial_guess_matern_constant_mean`` unless
    ``param_initial_guess`` is provided.

    Parameters
    ----------
    model : gpmp.core.Model
        GP model instance with a parameterized constant mean
        (``model.meantype == "parameterized"``).
    xi, zi : array_like, optional
        Observation arrays.
    dataloader : iterable, optional
        Dataloader alternative to ``xi, zi``.
    info : bool, default=False
        If True, return optimization diagnostics.
    bounds, bounds_auto, bounds_delta :
        Bounds configuration in normalized parameter space.
    method : {"SLSQP", "L-BFGS-B"}, default="SLSQP"
        Optimization method.
    method_options : dict, optional
        Extra options passed to SciPy ``minimize``.
    param_initial_guess : callable, optional
        Function used to compute missing initial values.

    Returns
    -------
    model : gpmp.core.Model
        Updated model.
    info_ret : dict | None
        Diagnostics dictionary if ``info=True``, else None.
    """
    if param_initial_guess is None:
        param_initial_guess = anisotropic_parameters_initial_guess_matern_constant_mean
    return update_parameters_sigma2_rho_constant_mean_with_ml(
        model,
        xi=xi,
        zi=zi,
        dataloader=dataloader,
        info=info,
        bounds=bounds,
        bounds_auto=bounds_auto,
        bounds_delta=bounds_delta,
        method=method,
        method_options=method_options,
        param_initial_guess=param_initial_guess,
    )


# ------------------------- sigma2_rho: REML -------------------------
def select_parameters_sigma2_rho_with_reml(
    model,
    xi=None,
    zi=None,
    dataloader=None,
    covparam0=None,
    info=False,
    verbosity=0,
    *,
    bounds=None,
    bounds_auto=True,
    bounds_delta=10.0,
    method="SLSQP",
    method_options=None,
    covparam_initial_guess=None,
):
    """
    Select ``sigma2_rho`` covariance parameters with REML.

    The covariance parameter convention is
    ``[log(sigma2), -log(rho_0), ..., -log(rho_{d-1})]``.

    Parameters
    ----------
    model : gpmp.core.Model
        GP model instance.
    xi, zi : array_like, optional
        Dataset arrays.
    dataloader : iterable, optional
        Dataloader alternative to ``xi, zi``.
    covparam0 : array_like, optional
        Initial covariance parameters. If None, the standard ``sigma2_rho``
        anisotropic initial guess is used unless ``covparam_initial_guess`` is
        provided.
    info : bool, default=False
        If True, return optimization diagnostics.
    verbosity : int, default=0
        Verbosity level forwarded to generic criterion selection.
    bounds, bounds_auto, bounds_delta :
        Bounds configuration in normalized parameter space.
    method : {"SLSQP", "L-BFGS-B"}, default="SLSQP"
        Optimization method.
    method_options : dict, optional
        Extra options passed to SciPy ``minimize``.
    covparam_initial_guess : callable, optional
        Function used to compute ``covparam0`` when ``covparam0`` is None.
        It must have signature ``f(model, xi, zi, dataloader)``.

    Returns
    -------
    model : gpmp.core.Model
        Updated model.
    info_ret : dict | None
        Diagnostics dictionary if ``info=True``, else None.
    """
    if covparam_initial_guess is None:
        covparam_initial_guess = anisotropic_parameters_initial_guess
    return select_parameters_with_criterion(
        model,
        negative_log_restricted_likelihood,
        xi=xi,
        zi=zi,
        dataloader=dataloader,
        covparam0=covparam0,
        info=info,
        verbosity=verbosity,
        bounds=bounds,
        bounds_auto=bounds_auto,
        bounds_delta=bounds_delta,
        method=method,
        method_options=method_options,
        covparam_initial_guess=covparam_initial_guess,
    )


def update_parameters_sigma2_rho_with_reml(
    model,
    xi=None,
    zi=None,
    dataloader=None,
    info=False,
    *,
    bounds=None,
    bounds_auto=True,
    bounds_delta=10.0,
    method="SLSQP",
    method_options=None,
    covparam_initial_guess=None,
):
    """
    Update ``sigma2_rho`` covariance parameters with REML.

    Parameters
    ----------
    model : gpmp.core.Model
        GP model instance.
    xi, zi : array_like, optional
        Observation arrays.
    dataloader : iterable, optional
        Dataloader alternative to ``xi, zi``.
    info : bool, default=False
        If True, return optimization diagnostics.
    bounds, bounds_auto, bounds_delta :
        Bounds configuration in normalized parameter space.
    method : {"SLSQP", "L-BFGS-B"}, default="SLSQP"
        Optimization method.
    method_options : dict, optional
        Extra options passed to SciPy ``minimize``.
    covparam_initial_guess : callable, optional
        Function used to initialize missing covariance parameters.

    Returns
    -------
    model : gpmp.core.Model
        Updated model.
    info_ret : dict | None
        Diagnostics dictionary if ``info=True``, else None.
    """
    if covparam_initial_guess is None:
        covparam_initial_guess = anisotropic_parameters_initial_guess
    return update_parameters_with_criterion(
        model,
        negative_log_restricted_likelihood,
        xi=xi,
        zi=zi,
        dataloader=dataloader,
        info=info,
        bounds=bounds,
        bounds_auto=bounds_auto,
        bounds_delta=bounds_delta,
        method=method,
        method_options=method_options,
        covparam_initial_guess=covparam_initial_guess,
    )


# ------------------------ sigma2_nu_rho: REML -----------------------
def select_parameters_sigma2_nu_rho_with_reml(
    model,
    xi=None,
    zi=None,
    dataloader=None,
    covparam0=None,
    info=False,
    verbosity=0,
    *,
    bounds=None,
    bounds_auto=True,
    bounds_delta=10.0,
    method="SLSQP",
    method_options=None,
    covparam_initial_guess=None,
):
    """
    Select ``sigma2_nu_rho`` covariance parameters with REML.

    The covariance parameter convention is
    ``[log(sigma2), log(nu), -log(rho_0), ..., -log(rho_{d-1})]``. If
    ``covparam0`` is None, the continuous-Matérn anisotropic initial guess is
    used unless ``covparam_initial_guess`` is provided.

    Parameters
    ----------
    model : gpmp.core.Model
        GP model instance.
    xi, zi : array_like, optional
        Observation arrays.
    dataloader : iterable, optional
        Dataloader alternative to ``xi, zi``.
    covparam0 : array_like, optional
        Initial covariance parameters.
    info : bool, default=False
        If True, return optimization diagnostics.
    verbosity : int, default=0
        Verbosity level forwarded to generic criterion selection.
    bounds, bounds_auto, bounds_delta :
        Bounds configuration in normalized parameter space.
    method : {"SLSQP", "L-BFGS-B"}, default="SLSQP"
        Optimization method.
    method_options : dict, optional
        Extra options passed to SciPy ``minimize``.
    covparam_initial_guess : callable, optional
        Function used to compute ``covparam0`` when it is not provided.

    Returns
    -------
    model : gpmp.core.Model
        Updated model.
    info_ret : dict | None
        Diagnostics dictionary if ``info=True``, else None.
    """
    if covparam_initial_guess is None:
        covparam_initial_guess = anisotropic_parameters_initial_guess_matern
    return select_parameters_with_criterion(
        model,
        negative_log_restricted_likelihood,
        xi=xi,
        zi=zi,
        dataloader=dataloader,
        covparam0=covparam0,
        info=info,
        verbosity=verbosity,
        bounds=bounds,
        bounds_auto=bounds_auto,
        bounds_delta=bounds_delta,
        method=method,
        method_options=method_options,
        covparam_initial_guess=covparam_initial_guess,
    )


def update_parameters_sigma2_nu_rho_with_reml(
    model,
    xi=None,
    zi=None,
    dataloader=None,
    info=False,
    *,
    bounds=None,
    bounds_auto=True,
    bounds_delta=10.0,
    method="SLSQP",
    method_options=None,
    covparam_initial_guess=None,
):
    """
    Update ``sigma2_nu_rho`` covariance parameters with REML.

    Current ``model.covparam`` is used as optimizer start when available.
    Missing covariance parameters are initialized with
    ``anisotropic_parameters_initial_guess_matern`` unless
    ``covparam_initial_guess`` is provided.

    Parameters
    ----------
    model : gpmp.core.Model
        GP model instance.
    xi, zi : array_like, optional
        Observation arrays.
    dataloader : iterable, optional
        Dataloader alternative to ``xi, zi``.
    info : bool, default=False
        If True, return optimization diagnostics.
    bounds, bounds_auto, bounds_delta :
        Bounds configuration in normalized parameter space.
    method : {"SLSQP", "L-BFGS-B"}, default="SLSQP"
        Optimization method.
    method_options : dict, optional
        Extra options passed to SciPy ``minimize``.
    covparam_initial_guess : callable, optional
        Function used to initialize missing covariance parameters.

    Returns
    -------
    model : gpmp.core.Model
        Updated model.
    info_ret : dict | None
        Diagnostics dictionary if ``info=True``, else None.
    """
    if covparam_initial_guess is None:
        covparam_initial_guess = anisotropic_parameters_initial_guess_matern
    return update_parameters_with_criterion(
        model,
        negative_log_restricted_likelihood,
        xi=xi,
        zi=zi,
        dataloader=dataloader,
        info=info,
        bounds=bounds,
        bounds_auto=bounds_auto,
        bounds_delta=bounds_delta,
        method=method,
        method_options=method_options,
        covparam_initial_guess=covparam_initial_guess,
    )


# --------------------- REMAP with power laws prior  ----------------------
def select_parameters_sigma2_rho_with_remap_power_laws_prior(
    model,
    xi=None,
    zi=None,
    dataloader=None,
    covparam0=None,
    info=False,
    verbosity=0,
    *,
    bounds=None,
    bounds_auto=True,
    bounds_delta=10.0,
    method="SLSQP",
    method_options=None,
    covparam_initial_guess=None,
):
    """
    Select covariance parameters with REMAP and power-law prior.

    Parameters
    ----------
    model : gpmp.core.Model
        GP model instance.
    xi, zi : array_like, optional
        Observation arrays.
    dataloader : iterable, optional
        Dataloader alternative to ``xi, zi``.
    covparam0 : array_like, optional
        Initial covariance parameters. If None, ``covparam_initial_guess`` is
        used when provided; otherwise the standard anisotropic initial guess is
        used.
    info : bool, default=False
        If True, return optimization diagnostics.
    verbosity : int, default=0
        Verbosity level forwarded to generic criterion selection.
    bounds, bounds_auto, bounds_delta :
        Bounds configuration in normalized parameter space.
    method : {"SLSQP", "L-BFGS-B"}, default="SLSQP"
        Optimization method.
    method_options : dict, optional
        Extra options passed to SciPy ``minimize``.
    covparam_initial_guess : callable, optional
        Function used to compute ``covparam0`` when ``covparam0`` is None.

    Returns
    -------
    model : gpmp.core.Model
        Updated model.
    info_ret : dict | None
        Diagnostics dictionary if ``info=True``, else None.
    """
    if covparam_initial_guess is None:
        covparam_initial_guess = anisotropic_parameters_initial_guess
    return select_parameters_with_criterion(
        model,
        neg_log_restricted_posterior_power_laws_prior,
        xi=xi,
        zi=zi,
        dataloader=dataloader,
        covparam0=covparam0,
        info=info,
        verbosity=verbosity,
        bounds=bounds,
        bounds_auto=bounds_auto,
        bounds_delta=bounds_delta,
        method=method,
        method_options=method_options,
        covparam_initial_guess=covparam_initial_guess,
    )


def update_parameters_sigma2_rho_with_remap_power_laws_prior(
    model,
    xi=None,
    zi=None,
    dataloader=None,
    info=False,
    *,
    bounds=None,
    bounds_auto=True,
    bounds_delta=10.0,
    method="SLSQP",
    method_options=None,
    covparam_initial_guess=None,
):
    """
    Update covariance parameters with REMAP and power-law prior.

    Parameters
    ----------
    model : gpmp.core.Model
        GP model instance.
    xi, zi : array_like, optional
        Observation arrays.
    dataloader : iterable, optional
        Dataloader alternative to ``xi, zi``.
    info : bool, default=False
        If True, return optimization diagnostics.
    bounds, bounds_auto, bounds_delta :
        Bounds configuration in normalized parameter space.
    method : {"SLSQP", "L-BFGS-B"}, default="SLSQP"
        Optimization method.
    method_options : dict, optional
        Extra options passed to SciPy ``minimize``.
    covparam_initial_guess : callable, optional
        Function used to initialize missing covariance parameters.

    Returns
    -------
    model : gpmp.core.Model
        Updated model.
    info_ret : dict | None
        Diagnostics dictionary if ``info=True``, else None.
    """
    if covparam_initial_guess is None:
        covparam_initial_guess = anisotropic_parameters_initial_guess
    return update_parameters_with_criterion(
        model,
        neg_log_restricted_posterior_power_laws_prior,
        xi=xi,
        zi=zi,
        dataloader=dataloader,
        info=info,
        bounds=bounds,
        bounds_auto=bounds_auto,
        bounds_delta=bounds_delta,
        method=method,
        method_options=method_options,
        covparam_initial_guess=covparam_initial_guess,
    )


# --------------------- REMAP with gaussian prior on logsigma2  --------------------
def select_parameters_sigma2_rho_with_remap_logsigma2_prior(
    model,
    xi=None,
    zi=None,
    dataloader=None,
    covparam0=None,
    info=False,
    verbosity=0,
    *,
    covparam0_prior=None,
    prior_gamma=None,
    prior_sigma2_coverage=None,
    covparam0_init=None,
    covparam_initial_guess=None,
    bounds=None,
    bounds_auto=True,
    bounds_delta=10.0,
    method="SLSQP",
    method_options=None,
):
    """
    Select covariance parameters with REMAP and Gaussian prior on ``log(sigma^2)``.

    Parameters
    ----------
    model : gpmp.core.Model
        GP model instance.
    xi, zi : array_like, optional
        Observation arrays.
    dataloader : iterable, optional
        Dataloader alternative to ``xi, zi``.
    covparam0 : array_like, optional
        Shared fallback covariance parameters. Used when one of
        ``covparam0_prior`` or ``covparam0_init`` is not provided.
    covparam0_prior : array_like, optional
        Covariance parameters used to define the prior center
        ``prior_log_sigma2_0``. If None, ``covparam_initial_guess`` is used
        when provided; otherwise the standard anisotropic initial guess is used.
    covparam0_init : array_like, optional
        Initial covariance parameters for optimization.
        If None, ``covparam0`` is used when provided; otherwise
        ``covparam_initial_guess`` is used when provided; otherwise the
        standard anisotropic initial guess is used.
    covparam_initial_guess : callable, optional
        Function used when ``covparam0_prior`` or ``covparam0_init`` must be
        computed. It must have signature ``f(model, xi, zi, dataloader)``.
    info : bool, default=False
        If True, return optimization diagnostics.
    verbosity : int, default=0
        Verbosity level forwarded to generic criterion selection.
    prior_gamma : float, optional
        Multiplicative factor around ``sigma2_0`` used for prior calibration.
        If None, the default configured in ``gpmp.kernel.prior_defaults`` is used.
    prior_sigma2_coverage : float, optional
        Central Gaussian probability mass assigned to
        ``[sigma2_0 / prior_gamma, sigma2_0 * prior_gamma]``.
        If None, the default configured in ``gpmp.kernel.prior_defaults`` is used.
    bounds, bounds_auto, bounds_delta :
        Bounds configuration in normalized parameter space.
    method : {"SLSQP", "L-BFGS-B"}, default="SLSQP"
        Optimization method.
    method_options : dict, optional
        Extra options passed to SciPy ``minimize``.

    Returns
    -------
    model : gpmp.core.Model
        Updated model.
    info_ret : dict | None
        Diagnostics dictionary if ``info=True``, else None.

    Notes
    -----
    The Gaussian prior center ``prior_log_sigma2_0`` is taken from
    ``covparam0_prior[0]``.
    """
    covparam0_prior, covparam0_init = resolve_covparam0_prior_and_init(
        model,
        xi=xi,
        zi=zi,
        dataloader=dataloader,
        covparam0=covparam0,
        covparam0_prior=covparam0_prior,
        covparam0_init=covparam0_init,
        covparam_initial_guess=covparam_initial_guess,
    )
    prior_gamma, prior_sigma2_coverage, _, _ = resolve_prior_defaults_for_selection(
        xi=xi,
        dataloader=dataloader,
        gamma=prior_gamma,
        sigma2_coverage=prior_sigma2_coverage,
    )
    prior_log_sigma2_0 = covparam0_prior[0]

    def criterion(m, covparam, x, z):
        return neg_log_restricted_posterior_logsigma2_prior(
            m,
            covparam,
            x,
            z,
            log_sigma2_0=prior_log_sigma2_0,
            gamma=prior_gamma,
            sigma2_coverage=prior_sigma2_coverage,
        )

    return select_parameters_with_criterion(
        model,
        criterion,
        xi=xi,
        zi=zi,
        dataloader=dataloader,
        covparam0=covparam0_init,
        info=info,
        verbosity=verbosity,
        bounds=bounds,
        bounds_auto=bounds_auto,
        bounds_delta=bounds_delta,
        method=method,
        method_options=method_options,
    )


def update_parameters_sigma2_rho_with_remap_logsigma2_prior(
    model,
    xi=None,
    zi=None,
    dataloader=None,
    info=False,
    verbosity=0,
    *,
    covparam0=None,
    covparam0_prior=None,
    covparam0_init=None,
    covparam_initial_guess=None,
    prior_gamma=None,
    prior_sigma2_coverage=None,
    bounds=None,
    bounds_auto=True,
    bounds_delta=10.0,
    method="SLSQP",
    method_options=None,
):
    """
    Update covariance parameters with REMAP and Gaussian prior on ``log(sigma^2)``.

    Parameters
    ----------
    model : gpmp.core.Model
        GP model instance.
    xi, zi : array_like, optional
        Observation arrays.
    dataloader : iterable, optional
        Dataloader alternative to ``xi, zi``.
    covparam0 : array_like, optional
        Shared fallback covariance parameters.
        If provided without ``covparam0_prior``, it is reused as prior anchor
        and a warning is emitted.
    info : bool, default=False
        If True, return optimization diagnostics.
    verbosity : int, default=0
        Verbosity level forwarded to the selector function.
    covparam0_prior : array_like, optional
        Covariance parameters used to anchor prior hyperparameters.
        If None, ``covparam0`` is used when provided; otherwise ``model.covparam``
        is used when available; otherwise ``covparam_initial_guess`` is used
        when provided; otherwise the standard anisotropic initial guess is used.
    covparam0_init : array_like, optional
        Initial covariance parameters for optimization.
        If None, uses ``covparam0`` when provided; otherwise falls back to
        ``model.covparam`` then ``covparam_initial_guess`` when provided,
        then the standard anisotropic initial guess.
    covparam_initial_guess : callable, optional
        Function used when fallback covariance parameters must be computed.
    prior_gamma : float, optional
        Multiplicative factor around ``sigma2_0`` used for prior calibration.
        If None, the default configured in ``gpmp.kernel.prior_defaults`` is used.
    prior_sigma2_coverage : float, optional
        Central Gaussian probability mass assigned to
        ``[sigma2_0 / prior_gamma, sigma2_0 * prior_gamma]``.
        If None, the default configured in ``gpmp.kernel.prior_defaults`` is used.
    bounds, bounds_auto, bounds_delta :
        Bounds configuration in normalized parameter space.
    method : {"SLSQP", "L-BFGS-B"}, default="SLSQP"
        Optimization method.
    method_options : dict, optional
        Extra options passed to SciPy ``minimize``.

    Returns
    -------
    model : gpmp.core.Model
        Updated model.
    info_ret : dict | None
        Diagnostics dictionary if ``info=True``, else None.
    """
    covparam0_prior, covparam0_init = resolve_covparam0_roles_for_update(
        model,
        xi=xi,
        zi=zi,
        dataloader=dataloader,
        covparam0=covparam0,
        covparam0_prior=covparam0_prior,
        covparam0_init=covparam0_init,
        covparam_initial_guess=covparam_initial_guess,
    )
    return select_parameters_sigma2_rho_with_remap_logsigma2_prior(
        model,
        xi=xi,
        zi=zi,
        dataloader=dataloader,
        covparam0=covparam0,
        covparam0_prior=covparam0_prior,
        covparam0_init=covparam0_init,
        covparam_initial_guess=covparam_initial_guess,
        info=info,
        verbosity=verbosity,
        prior_gamma=prior_gamma,
        prior_sigma2_coverage=prior_sigma2_coverage,
        bounds=bounds,
        bounds_auto=bounds_auto,
        bounds_delta=bounds_delta,
        method=method,
        method_options=method_options,
    )


# ------------------ REMAP with priors on logsigma2 and logrho  -------------------
def select_parameters_sigma2_rho_with_remap_logsigma2_logrho_prior(
    model,
    xi=None,
    zi=None,
    dataloader=None,
    covparam0=None,
    info=False,
    verbosity=0,
    *,
    covparam0_prior=None,
    prior_gamma=None,
    prior_sigma2_coverage=None,
    prior_rho_min_range_factor=None,
    prior_logrho_min=None,
    prior_log_sigma2_0=None,
    prior_logrho_0=None,
    prior_alpha=None,
    covparam0_init=None,
    covparam_initial_guess=None,
    bounds=None,
    bounds_auto=True,
    bounds_delta=10.0,
    method="SLSQP",
    method_options=None,
):
    """
    Select covariance parameters with REMAP and priors on ``log(sigma^2)`` and ``logrho``.

    The optimized objective is a regularized REML criterion:

    .. math::

        J(\\theta) =
        -\\log p(z \\mid x, \\theta)_{\\mathrm{REML}}
        - \\log p_{\\sigma^2}(\\theta)
        - \\log p_{\\rho}(\\theta),

    where ``theta = covparam``, ``log(sigma^2)=covparam[0]`` and
    ``logrho=-covparam[1:]``.

    This criterion assumes the covariance parameter convention
    ``[log(sigma2), -log(rho_0), ..., -log(rho_{d-1})]``. Covariance models with
    additional parameters, such as continuous-Matérn ``log(nu)``, need a prior
    criterion that treats those parameters separately.

    ``log p_{\\sigma^2}`` is Gaussian in ``log(sigma^2)`` and centered at
    ``prior_log_sigma2_0`` inferred from ``covparam0_prior`` (or overridden by
    ``prior_log_sigma2_0`` when provided). Its log-space standard
    deviation is calibrated from ``prior_gamma`` and ``prior_sigma2_coverage`` so that
    ``P(sigma2_0 / prior_gamma <= sigma^2 <= sigma2_0 * prior_gamma) = prior_sigma2_coverage``.

    ``log p_{\\rho}`` is a barrier + linear-tail prior in ``logrho``:
    componentwise support is ``logrho > prior_logrho_min``, the minimum is at
    ``prior_logrho_0``, and ``prior_alpha`` controls the right-tail linear slope.

    When ``prior_logrho_min`` is not provided, it is inferred from observation points
    by combining a minimum-gap bound and a range-based safeguard controlled by
    ``prior_rho_min_range_factor``.

    Parameters
    ----------
    model : gpmp.core.Model
        GP model instance.
    xi, zi : array_like, optional
        Observation arrays.
    dataloader : iterable, optional
        Dataloader alternative to ``xi, zi``.
    covparam0 : array_like, optional
        Shared fallback covariance parameters. Used when one of
        ``covparam0_prior`` or ``covparam0_init`` is not provided.
    covparam0_prior : array_like, optional
        Covariance parameters used to anchor prior hyperparameters.
        If None, ``covparam_initial_guess`` is used when provided; otherwise
        the standard anisotropic initial guess is used.
    covparam0_init : array_like, optional
        Initial covariance parameters for optimization.
        If None, ``covparam0`` is used when provided; otherwise
        ``covparam_initial_guess`` is used when provided; otherwise the
        standard anisotropic initial guess is used.
    covparam_initial_guess : callable, optional
        Function used when ``covparam0_prior`` or ``covparam0_init`` must be
        computed. It must have signature ``f(model, xi, zi, dataloader)``.
    info : bool, default=False
        If True, return optimization diagnostics.
    verbosity : int, default=0
        Verbosity level forwarded to generic criterion selection.
    prior_gamma : float, optional
        Multiplicative factor around ``sigma2_0`` used for prior calibration.
        If None, the default configured in ``gpmp.kernel.prior_defaults`` is used.
    prior_sigma2_coverage : float, optional
        Central Gaussian probability mass assigned to
        ``[sigma2_0 / prior_gamma, sigma2_0 * prior_gamma]``.
        If None, the default configured in ``gpmp.kernel.prior_defaults`` is used.
    prior_rho_min_range_factor : float, optional
        Safeguard factor used when ``prior_logrho_min`` is inferred from data.
        It defines the range-based candidate lower bound
        ``log(range(x[:, j]) * prior_rho_min_range_factor)`` is
        applied in addition to the minimum-gap bound.
        If None, the default configured in ``gpmp.kernel.prior_defaults`` is used.
    prior_logrho_min : array_like, optional
        Lower bounds for ``logrho`` prior support.
    prior_log_sigma2_0 : float, optional
        Override for the Gaussian prior center on ``log(sigma^2)``.
        If None, ``covparam0_prior[0]`` is used.
    prior_logrho_0 : array_like, optional
        Override reference values for ``logrho`` prior.
        If None, ``-covparam0_prior[1:]`` is used.
    prior_alpha : float, optional
        Linear right-tail slope of the ``logrho`` barrier-linear prior.
        If None, the default configured in ``gpmp.kernel.prior_defaults`` is used.
    bounds, bounds_auto, bounds_delta :
        Bounds configuration in normalized parameter space.
    method : {"SLSQP", "L-BFGS-B"}, default="SLSQP"
        Optimization method.
    method_options : dict, optional
        Extra options passed to SciPy ``minimize``.

    Returns
    -------
    model : gpmp.core.Model
        Updated model.
    info_ret : dict | None
        Diagnostics dictionary if ``info=True``, else None.

    Notes
    -----
    ``covparam0`` anchors prior hyperparameters by default. This behavior can
    be overridden by passing ``prior_log_sigma2_0`` and/or ``prior_logrho_0`` explicitly.

    If ``prior_logrho_min`` is None, this function uses:
    - ``xi`` if provided, else
    - ``dataloader.dataset.x_list`` (when available).
    The inferred bound is the componentwise maximum of:
    ``log(min_nonzero_gap)`` and ``log(range * prior_rho_min_range_factor)``.
    """
    covparam0_prior, covparam0_init = resolve_covparam0_prior_and_init(
        model,
        xi=xi,
        zi=zi,
        dataloader=dataloader,
        covparam0=covparam0,
        covparam0_prior=covparam0_prior,
        covparam0_init=covparam0_init,
        covparam_initial_guess=covparam_initial_guess,
    )
    (
        prior_gamma,
        prior_sigma2_coverage,
        prior_alpha,
        prior_rho_min_range_factor,
        prior_log_sigma2_0,
        prior_logrho_0,
        prior_logrho_min,
    ) = resolve_logsigma2_logrho_prior_args(
        covparam0_prior=covparam0_prior,
        xi=xi,
        dataloader=dataloader,
        prior_gamma=prior_gamma,
        prior_sigma2_coverage=prior_sigma2_coverage,
        prior_alpha=prior_alpha,
        prior_rho_min_range_factor=prior_rho_min_range_factor,
        prior_log_sigma2_0=prior_log_sigma2_0,
        prior_logrho_0=prior_logrho_0,
        prior_logrho_min=prior_logrho_min,
    )

    def criterion(m, covparam, x, z):
        return neg_log_restricted_posterior_logsigma2_and_logrho_prior(
            m,
            covparam,
            x,
            z,
            log_sigma2_0=prior_log_sigma2_0,
            gamma=prior_gamma,
            sigma2_coverage=prior_sigma2_coverage,
            logrho_min=prior_logrho_min,
            logrho_0=prior_logrho_0,
            alpha=prior_alpha,
        )

    return select_parameters_with_criterion(
        model,
        criterion,
        xi=xi,
        zi=zi,
        dataloader=dataloader,
        covparam0=covparam0_init,
        info=info,
        verbosity=verbosity,
        bounds=bounds,
        bounds_auto=bounds_auto,
        bounds_delta=bounds_delta,
        method=method,
        method_options=method_options,
    )


def update_parameters_sigma2_rho_with_remap_logsigma2_logrho_prior(
    model,
    xi=None,
    zi=None,
    dataloader=None,
    info=False,
    verbosity=0,
    *,
    covparam0=None,
    covparam0_prior=None,
    covparam0_init=None,
    covparam_initial_guess=None,
    prior_gamma=None,
    prior_sigma2_coverage=None,
    prior_rho_min_range_factor=None,
    prior_logrho_min=None,
    prior_log_sigma2_0=None,
    prior_logrho_0=None,
    prior_alpha=None,
    bounds=None,
    bounds_auto=True,
    bounds_delta=10.0,
    method="SLSQP",
    method_options=None,
):
    """
    Update covariance parameters with REMAP and priors on ``log(sigma^2)`` and ``logrho``.

    Parameters
    ----------
    model : gpmp.core.Model
        GP model instance.
    xi, zi : array_like, optional
        Observation arrays.
    dataloader : iterable, optional
        Dataloader alternative to ``xi, zi``.
    covparam0 : array_like, optional
        Shared fallback covariance parameters.
        If provided without ``covparam0_prior``, it is reused as prior anchor
        and a warning is emitted.
    info : bool, default=False
        If True, return optimization diagnostics.
    verbosity : int, default=0
        Verbosity level forwarded to the selector function.
    covparam0_prior : array_like, optional
        Covariance parameters used to anchor prior hyperparameters.
        If None, ``covparam0`` is used when provided; otherwise ``model.covparam``
        is used when available; otherwise ``covparam_initial_guess`` is used
        when provided; otherwise the standard anisotropic initial guess is used.
    covparam0_init : array_like, optional
        Initial covariance parameters for optimization.
        If None, uses ``covparam0`` when provided; otherwise falls back to
        ``model.covparam`` then ``covparam_initial_guess`` when provided,
        then the standard anisotropic initial guess.
    covparam_initial_guess : callable, optional
        Function used when fallback covariance parameters must be computed.
    prior_gamma, prior_sigma2_coverage, prior_rho_min_range_factor :
        Prior hyperparameters forwarded to
        ``select_parameters_sigma2_rho_with_remap_logsigma2_logrho_prior``.
        Missing values are resolved from ``gpmp.kernel.prior_defaults``.
    prior_logrho_min, prior_log_sigma2_0, prior_logrho_0, prior_alpha :
        Optional prior overrides forwarded to the selector function.
    bounds, bounds_auto, bounds_delta, method, method_options :
        Optimization settings forwarded to the selector function.
    """
    covparam0_prior, covparam0_init = resolve_covparam0_roles_for_update(
        model,
        xi=xi,
        zi=zi,
        dataloader=dataloader,
        covparam0=covparam0,
        covparam0_prior=covparam0_prior,
        covparam0_init=covparam0_init,
        covparam_initial_guess=covparam_initial_guess,
    )
    return select_parameters_sigma2_rho_with_remap_logsigma2_logrho_prior(
        model,
        xi=xi,
        zi=zi,
        dataloader=dataloader,
        covparam0=covparam0,
        covparam0_prior=covparam0_prior,
        covparam0_init=covparam0_init,
        covparam_initial_guess=covparam_initial_guess,
        info=info,
        verbosity=verbosity,
        prior_gamma=prior_gamma,
        prior_sigma2_coverage=prior_sigma2_coverage,
        prior_rho_min_range_factor=prior_rho_min_range_factor,
        prior_logrho_min=prior_logrho_min,
        prior_log_sigma2_0=prior_log_sigma2_0,
        prior_logrho_0=prior_logrho_0,
        prior_alpha=prior_alpha,
        bounds=bounds,
        bounds_auto=bounds_auto,
        bounds_delta=bounds_delta,
        method=method,
        method_options=method_options,
    )
