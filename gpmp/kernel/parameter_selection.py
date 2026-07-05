# gpmp/kernel/parameter_selection.py
# --------------------------------------------------------------
# Author: Emmanuel Vazquez <emmanuel.vazquez@centralesupelec.fr>
# Copyright (c) 2022-2026, CentraleSupelec
# License: GPLv3 (see LICENSE)
# --------------------------------------------------------------
"""
Kernel parameter-selection criteria and optimization interfaces.
"""

import time
import numpy as np
from scipy.optimize import minimize
import gpmp.num as gnp

from .utils import check_xi_zi_or_loader
from .initialization import _compute_covparam_initial_guess


# ---------------------- criterion + gradient maker --------------------
def make_selection_criterion_with_gradient(
    model,
    selection_criterion,
    xi=None,
    zi=None,
    dataloader=None,
    batches_per_eval=0,
    parameterized_mean=False,
    meanparam_len=1,
):
    """
    Build criterion wrappers for value/gradient optimization and diagnostics.

    Parameters
    ----------
    model : gpmp.core.Model
        GP model instance passed to ``selection_criterion``.
    selection_criterion : callable
        Criterion function. When ``parameterized_mean`` is False, the expected
        signature is ``f(model, covparam, xi, zi)``. When
        ``parameterized_mean`` is True, the expected signature is
        ``f(model, meanparam, covparam, xi, zi)``.
    xi, zi : array_like, optional
        Observation arrays used for criterion evaluation.
    dataloader : iterable, optional
        Dataloader used instead of ``xi, zi``.
        Batches must be yielded as ``(xb, zb)``.
    batches_per_eval : int, default=0
        Number of batches used per criterion call when ``dataloader`` is
        provided. Use ``0`` to iterate over the full loader at each
        evaluation. Use a positive value to evaluate exactly that many batches
        per call; the iterator cycles when needed.
    parameterized_mean : bool, default=False
        Whether the criterion depends on explicit mean parameters.
    meanparam_len : int, default=1
        Number of leading parameters in the optimization vector assigned to the
        mean model.

    Returns
    -------
    evaluate : callable
        Value function with gradient-enabled behavior from backend wrapper.
    evaluate_pre_grad : callable
        Value function intended to be called just before ``gradient`` in
        optimization loops.
    evaluate_no_grad : callable
        Criterion evaluation function without gradient tracking.
    gradient : callable
        Gradient function with respect to optimization parameters.

    Notes
    -----
    Exactly one data source must be provided: either observation arrays
    ``(xi, zi)`` or ``dataloader``.

    Internally, this function wraps ``selection_criterion`` into an adapter
    accepting either covariance parameters only or concatenated
    ``[meanparam, covparam]`` parameters.

    For array data it uses ``gnp.DifferentiableSelectionCriterion``.
    For loader data it uses ``gnp.BatchDifferentiableSelectionCriterion``.

    The four returned callables are complementary. ``evaluate`` and
    ``evaluate_pre_grad`` are used for optimizer value calls, ``gradient`` is
    used for optimizer gradient calls, and ``evaluate_no_grad`` is used for
    diagnostics and sampling paths where gradients are not required.
    """
    data_source = check_xi_zi_or_loader(xi, zi, dataloader)

    if parameterized_mean:

        def crit_(param, xi, zi):
            meanparam = param[:meanparam_len]
            covparam = param[meanparam_len:]
            return selection_criterion(model, meanparam, covparam, xi, zi)

    else:

        def crit_(covparam, xi, zi):
            return selection_criterion(model, covparam, xi, zi)

    if data_source == "arrays":
        xi_ = gnp.asarray(xi)
        zi_ = gnp.asarray(zi)
        crit = gnp.DifferentiableSelectionCriterion(crit_, xi_, zi_)
    else:
        crit = gnp.BatchDifferentiableSelectionCriterion(
            crit_, dataloader, batches_per_eval=batches_per_eval
        )
    return crit.evaluate, crit.evaluate_pre_grad, crit.evaluate_no_grad, crit.gradient


# ------------------------------ optimizer -----------------------------
def autoselect_parameters(
    p0,
    criterion,
    gradient,
    bounds=None,
    bounds_auto=True,
    bounds_delta=10.0,
    silent=True,
    info=False,
    method="SLSQP",
    method_options=None,
):
    """
    Minimize a scalar selection criterion with SciPy.

    Parameters
    ----------
    p0 : array_like
        Initial parameter vector.
    criterion : callable
        Objective function ``criterion(p) -> scalar``.
    gradient : callable
        Gradient function ``gradient(p) -> array_like``.
    bounds : sequence of tuple, optional
        Bounds passed to SciPy in normalized parameter space.
    bounds_auto : bool, default=True
        If True and ``bounds`` is None, construct local bounds around ``p0``
        using ``bounds_delta`` and internal safety limits.
    bounds_delta : float, default=10.0
        Half-width used for automatic local bounds.
    silent : bool, default=True
        If False, enable solver output.
    info : bool, default=False
        If True, return the full SciPy result object.
    method : {"SLSQP", "L-BFGS-B"}, default="SLSQP"
        Optimization method.
    method_options : dict, optional
        Additional options passed to SciPy ``minimize``.

    Returns
    -------
    p_opt : array_like
        Best parameter vector found.
    info_ret : scipy.optimize.OptimizeResult or None
        Optimization diagnostics if ``info=True``, else None.

    Notes
    -----
    Optimization wrapper behavior:

    1. Builds SciPy options from method-specific defaults and user
       ``method_options``.
    2. Tracks full optimization history (parameter vectors and criterion values).
    3. If the final SciPy result is worse than the best visited point, replaces
       the returned solution by the best seen one and sets
       ``best_value_returned=False`` in the result object.

    Exception handling:
    criterion evaluation exceptions caused by linear-algebra failures are mapped
    to ``+inf`` inside ``criterion_with_history`` so optimization can continue.
    Other exceptions are re-raised.

    Added fields in returned ``OptimizeResult`` (when ``info=True``):
    ``history_params``, ``history_criterion``, ``initial_params``,
    ``final_params``, ``bounds``, ``selection_criterion``, ``total_time``,
    and ``best_value_returned``.
    """
    if method_options is None:
        method_options = {}
    tic = time.time()

    # local tube if needed
    safe_lower, safe_upper = -500, 500  # FIXME
    if bounds is None and bounds_auto:
        bounds = [
            (
                max(param - bounds_delta, safe_lower),
                min(param + bounds_delta, safe_upper),
            )
            for param in p0
        ]

    history_params, history_criterion = [], []
    best_params, best_criterion = None, float("inf")

    def record(p, J):
        nonlocal best_params, best_criterion
        history_params.append(p.copy())
        history_criterion.append(J)
        if J < best_criterion:
            best_criterion, best_params = J, p.copy()

    _is_linalg_exception = getattr(gnp, "_is_linalg_exception", None)

    def criterion_with_history(p):
        try:
            J = criterion(p)
        except Exception as exc:
            if callable(_is_linalg_exception) and _is_linalg_exception(exc):
                J = np.inf
            else:
                raise
        record(p, J)
        return J

    options = {"disp": not silent}
    if method == "L-BFGS-B":
        options.update(
            dict(
                maxcor=20,
                ftol=1e-6,
                gtol=1e-5,
                eps=1e-8,
                maxfun=15000,
                maxiter=15000,
                maxls=40,
                iprint=-1,
            )
        )
    elif method == "SLSQP":
        options.update(dict(ftol=1e-6, eps=1e-8, maxiter=15000))
    else:
        raise ValueError("Optimization method not implemented.")
    options.update(method_options)

    r = minimize(
        criterion_with_history,
        p0,
        method=method,
        jac=gradient,
        bounds=bounds,
        options=options,
    )

    # ensure returning best seen
    if r.fun > best_criterion:
        r.x, r.fun, r.best_value_returned = best_params, best_criterion, False
    else:
        r.best_value_returned = True

    r.history_params = history_params
    r.history_criterion = history_criterion
    r.initial_params = p0
    r.final_params = r.x
    r.bounds = bounds
    r.selection_criterion = criterion
    r.total_time = time.time() - tic

    return (r.x, r) if info else (r.x, None)


# -------------------- high-level parameter selection procedures  ------------
def select_parameters_with_criterion(
    model,
    criterion,
    xi=None,
    zi=None,
    dataloader=None,
    meanparam0=None,
    covparam0=None,
    parameterized_mean=False,
    meanparam_len=1,
    info=False,
    verbosity=0,
    *,
    bounds=None,
    bounds_auto=True,
    bounds_delta=10.0,
    batches_per_eval=0,
    method="SLSQP",
    method_options=None,
    covparam_initial_guess=None,
):
    """
    Optimize model parameters using a user-supplied selection criterion.

    Parameters
    ----------
    model : gpmp.core.Model
        GP model whose parameters are optimized.
    criterion : callable
        Criterion minimized by SciPy.

        Expected signatures:

        - ``criterion(model, covparam, xi, zi)`` when ``parameterized_mean=False``
        - ``criterion(model, meanparam, covparam, xi, zi)`` when
          ``parameterized_mean=True``.
    xi, zi : array_like, optional
        Dataset arrays. Must be provided together unless ``dataloader`` is
        used instead.
    dataloader : iterable, optional
        Dataloader alternative to ``xi, zi``. Must yield batches
        ``(xb, zb)`` compatible with ``criterion``.
    meanparam0, covparam0 : array_like, optional
        Initial parameters in normalized space.
        If ``covparam0`` is None, ``covparam_initial_guess`` is used when
        provided.
    parameterized_mean : bool, default False
        If True, optimize both mean and covariance parameters jointly using the
        concatenated vector ``[meanparam, covparam]``.
    meanparam_len : int, default 1
        Number of leading entries in the concatenated vector corresponding to
        mean parameters.
    info : bool, default False
        If True, return optimization diagnostics.
    verbosity : int, default 0
        0: silent, 1: short progress message, 2: SciPy solver output.
    bounds, bounds_auto, bounds_delta :
        Bounds configuration in normalized parameter space, forwarded to
        ``autoselect_parameters``.
    batches_per_eval : int, default 0
        Number of loader batches per objective call when using ``dataloader``.
        ``0`` means one full pass over loader per criterion evaluation.
        ``>0`` means evaluate on exactly that many batches (with iterator cycling).
    method : str, default "SLSQP"
        Optimization method ("SLSQP" or "L-BFGS-B").
    method_options : dict, optional
        Extra options passed to SciPy ``minimize``.
    covparam_initial_guess : callable, optional
        Function used to compute ``covparam0`` when ``covparam0`` is None.
        It must have signature ``f(model, xi, zi, dataloader)``.

    Returns
    -------
    model : gpmp.core.Model
        Model with updated parameters.
    info_ret : dict | None
        Diagnostics dictionary if ``info=True``, else None.

    Notes
    -----
    Data source contract:
    exactly one of ``(xi, zi)`` or ``dataloader`` must be provided.

    Internally, this function constructs four complementary criterion
    callables from ``make_selection_criterion_with_gradient`` required by
    optimization and diagnostics, then optimizes with ``autoselect_parameters``.

    When ``info=True``, the returned diagnostics include optimization metadata
    (history, timing, parameters) and both callable criteria:
    ``selection_criterion`` and ``selection_criterion_nograd``.
    """
    if method_options is None:
        method_options = {}

    tic = time.time()
    _source = check_xi_zi_or_loader(xi, zi, dataloader)

    if covparam0 is None:
        if covparam_initial_guess is None:
            raise ValueError(
                "covparam0 or covparam_initial_guess must be provided."
            )
        covparam0 = _compute_covparam_initial_guess(
            model, xi, zi, dataloader, covparam_initial_guess
        )

    if parameterized_mean:
        if meanparam0 is None:
            raise ValueError(
                "meanparam0 must be provided when parameterized_mean=True."
            )
        param0 = gnp.concatenate([meanparam0, covparam0])
    else:
        param0 = covparam0

    crit, crit_pre_grad, crit_no_grad, crit_grad = (
        make_selection_criterion_with_gradient(
            model,
            criterion,
            xi,
            zi,
            dataloader,
            batches_per_eval=batches_per_eval,
            parameterized_mean=parameterized_mean,
            meanparam_len=meanparam_len,
        )
    )

    silent = not (verbosity == 2)
    if verbosity == 1:
        print("Parameter selection using custom criterion...")

    param_opt, info_ret = autoselect_parameters(
        param0,
        crit_pre_grad,
        crit_grad,
        bounds=bounds,
        bounds_auto=bounds_auto,
        bounds_delta=bounds_delta,
        silent=silent,
        info=True,
        method=method,
        method_options=method_options,
    )

    if verbosity == 1:
        print("done.")

    # split back
    if parameterized_mean:
        meanparam_opt = param_opt[:meanparam_len]
        covparam_opt = param_opt[meanparam_len:]
        model.meanparam = gnp.asarray(meanparam_opt)
    else:
        meanparam_opt = None
        covparam_opt = param_opt
    model.covparam = gnp.asarray(covparam_opt)

    if info:
        info_ret["meanparam0"] = gnp.to_np(meanparam0) if parameterized_mean else None
        info_ret["covparam0"] = gnp.to_np(covparam0)
        info_ret["meanparam"] = meanparam_opt
        info_ret["covparam"] = covparam_opt
        info_ret["selection_criterion"] = crit
        info_ret["selection_criterion_nograd"] = crit_no_grad
        info_ret["time"] = time.time() - tic
        return model, info_ret
    return model, None


def update_parameters_with_criterion(
    model,
    criterion,
    xi=None,
    zi=None,
    dataloader=None,
    parameterized_mean=False,
    meanparam_len=1,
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
    Update model parameters using current model parameters as initialization.

    Parameters
    ----------
    model : gpmp.core.Model
        GP model instance to update.
    criterion : callable
        Selection criterion to minimize.
    xi, zi : array_like, optional
        Dataset arrays.
    dataloader : iterable, optional
        Dataloader alternative to ``xi, zi``.
    parameterized_mean : bool, default=False
        Whether mean parameters are optimized jointly.
    meanparam_len : int, default=1
        Number of mean parameters in concatenated vectors.
    info : bool, default=False
        If True, return optimization diagnostics.
    bounds, bounds_auto, bounds_delta :
        Bounds configuration in normalized parameter space.
    method : {"SLSQP", "L-BFGS-B"}, default="SLSQP"
        Optimization method.
    method_options : dict, optional
        Extra options passed to SciPy ``minimize``.
    covparam_initial_guess : callable, optional
        Function used to initialize missing covariance parameters. It must have
        signature ``f(model, xi, zi, dataloader)``.

    Returns
    -------
    model : gpmp.core.Model
        Updated model.
    info_ret : dict | None
        Diagnostics dictionary if ``info=True``, else None.
    """
    return select_parameters_with_criterion(
        model,
        criterion,
        xi=xi,
        zi=zi,
        dataloader=dataloader,
        meanparam0=model.meanparam if parameterized_mean else None,
        covparam0=model.covparam,
        parameterized_mean=parameterized_mean,
        meanparam_len=meanparam_len,
        info=info,
        verbosity=0,
        bounds=bounds,
        bounds_auto=bounds_auto,
        bounds_delta=bounds_delta,
        method=method,
        method_options=method_options,
        covparam_initial_guess=covparam_initial_guess,
    )


# ------------------------- objective wrappers -------------------------
def negative_log_likelihood_zero_mean(model, covparam, xi, zi):
    """
    Evaluate the negative log-likelihood for a zero-mean GP model.

    Parameters
    ----------
    model : gpmp.core.Model
        GP model instance.
    covparam : array_like
        Covariance parameter vector.
    xi, zi : array_like
        Observation points and observed values.

    Returns
    -------
    scalar
        Negative log-likelihood value.
    """
    return model.negative_log_likelihood_zero_mean(covparam, xi, zi)


def negative_log_likelihood(model, meanparam, covparam, xi, zi):
    """
    Evaluate the negative log-likelihood for a GP model with mean parameters.

    Parameters
    ----------
    model : gpmp.core.Model
        GP model instance.
    meanparam : array_like
        Mean-function parameter vector.
    covparam : array_like
        Covariance parameter vector.
    xi, zi : array_like
        Observation points and observed values.

    Returns
    -------
    scalar
        Negative log-likelihood value.
    """
    return model.negative_log_likelihood(meanparam, covparam, xi, zi)


def negative_log_restricted_likelihood(model, covparam, xi, zi):
    """
    Evaluate the negative restricted log-likelihood (REML criterion).

    Parameters
    ----------
    model : gpmp.core.Model
        GP model instance.
    covparam : array_like
        Covariance parameter vector.
    xi, zi : array_like
        Observation points and observed values.

    Returns
    -------
    scalar
        Negative restricted log-likelihood value.
    """
    return model.negative_log_restricted_likelihood(covparam, xi, zi)
