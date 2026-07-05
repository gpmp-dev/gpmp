# gpmp/kernel/__init__.py
# --------------------------------------------------------------
# Author: Emmanuel Vazquez <emmanuel.vazquez@centralesupelec.fr>
# Copyright (c) 2022-2026, CentraleSupelec
# License: GPLv3 (see LICENSE)
# --------------------------------------------------------------
"""
Covariance functions and covariance-parameter selection tools.

The :mod:`gpmp.kernel` package supplies the covariance side of
:class:`gpmp.core.Model`: correlation kernels, covariance functions,
covariance-parameter initialization procedures, parameter-selection methods,
empirical bounds, and prior terms. The core model stores the callables and
evaluates prediction, likelihood, leave-one-out, and sample-path computations.

Functions in this package use :mod:`gpmp.num` backend objects and plain
parameter vectors. :mod:`gpmp.parameter` objects are optional display and
inspection objects.

Modules
-------
exponential
    Exponential kernel.
squared_exponential
    Squared-exponential kernel.
matern
    Matérn family of kernels with half-integer and continuous regularity.
bounds
    Empirical parameter bounds (variance, length scales).
initialization
    Initialization heuristics for covariance parameters.
parameter_selection
    Generic parameter optimization and selection criteria.
parameter_selection_methods
    ML, REML, and REMAP selection methods for named covariance-parameter
    conventions.
priors
    Log-prior formulations (Jeffreys, power-law, reference).
prior_defaults
    Default hyperparameters used by prior-based selection criteria.
utils
    Internal data preparation and validation functions.

Public API
-----------
- Exponential kernel:
    exponential_kernel
- Squared-exponential kernel:
    squared_exponential_kernel, squared_exponential_covariance
- Matérn kernels:
    matern12_kernel, matern32_kernel, matern52_kernel,
    maternp_kernel, maternp_covariance,
    matern_kernel, matern_covariance
- Utilities for parameter selection:
    anisotropic_parameters_initial_guess
    select_parameters_sigma2_rho_with_reml
    select_parameters_sigma2_rho_with_remap_logsigma2_logrho_prior
"""

from .exponential import exponential_kernel
from .squared_exponential import (
    squared_exponential_kernel,
    squared_exponential_covariance,
)
from .matern import (
    matern12_kernel,
    matern32_kernel,
    matern52_kernel,
    maternp_kernel,
    maternp_covariance,
    matern_kernel,
    matern_covariance,
)

# Optional imports from kernel tools (keep lazy import style for heavy ones)
from .initialization import (
    anisotropic_parameters_initial_guess,
    anisotropic_parameters_initial_guess_matern,
    anisotropic_parameters_initial_guess_matern_constant_mean,
    anisotropic_parameters_initial_guess_constant_mean,
    anisotropic_parameters_initial_guess_zero_mean,
)
from .parameter_selection import (
    negative_log_likelihood_zero_mean,
    negative_log_likelihood,
    negative_log_restricted_likelihood,
    make_selection_criterion_with_gradient,
    autoselect_parameters,
    select_parameters_with_criterion,
    update_parameters_with_criterion,
)
from .parameter_selection_methods import (
    select_parameters_sigma2_rho_constant_mean_with_ml,
    update_parameters_sigma2_rho_constant_mean_with_ml,
    select_parameters_sigma2_nu_rho_constant_mean_with_ml,
    update_parameters_sigma2_nu_rho_constant_mean_with_ml,
    select_parameters_sigma2_rho_with_reml,
    update_parameters_sigma2_rho_with_reml,
    select_parameters_sigma2_nu_rho_with_reml,
    update_parameters_sigma2_nu_rho_with_reml,
    select_parameters_sigma2_rho_with_remap_power_laws_prior,
    update_parameters_sigma2_rho_with_remap_power_laws_prior,
    select_parameters_sigma2_rho_with_remap_logsigma2_prior,
    update_parameters_sigma2_rho_with_remap_logsigma2_prior,
    select_parameters_sigma2_rho_with_remap_logsigma2_logrho_prior,
    update_parameters_sigma2_rho_with_remap_logsigma2_logrho_prior,
)
from .prior_helpers import compute_logrho_min_from_xi
from .priors import (
    log_prior_jeffreys_variance,
    log_prior_power_law,
    log_prior_gaussian_logsigma2,
    neglog_f_logrho,
    log_prior_logrho_barrier_linear,
    log_prior_reference,
    neg_log_restricted_posterior_power_laws_prior,
    neg_log_restricted_posterior_logsigma2_prior,
    neg_log_restricted_posterior_with_logrho_prior,
    neg_log_restricted_posterior_logsigma2_and_logrho_prior,
)

from .bounds import (
    empirical_bounds_factory,
)
from . import prior_defaults

__all__ = [
    # Kernels
    "exponential_kernel",
    "squared_exponential_kernel",
    "squared_exponential_covariance",
    "matern12_kernel",
    "matern32_kernel",
    "matern52_kernel",
    "maternp_kernel",
    "maternp_covariance",
    "matern_kernel",
    "matern_covariance",
    # Initialization
    "anisotropic_parameters_initial_guess",
    "anisotropic_parameters_initial_guess_matern",
    "anisotropic_parameters_initial_guess_matern_constant_mean",
    "anisotropic_parameters_initial_guess_constant_mean",
    "anisotropic_parameters_initial_guess_zero_mean",
    # Parameter selection
    "negative_log_likelihood_zero_mean",
    "negative_log_likelihood",
    "negative_log_restricted_likelihood",
    "make_selection_criterion_with_gradient",
    "autoselect_parameters",
    "select_parameters_sigma2_rho_constant_mean_with_ml",
    "update_parameters_sigma2_rho_constant_mean_with_ml",
    "select_parameters_sigma2_nu_rho_constant_mean_with_ml",
    "update_parameters_sigma2_nu_rho_constant_mean_with_ml",
    "select_parameters_sigma2_rho_with_reml",
    "update_parameters_sigma2_rho_with_reml",
    "select_parameters_sigma2_nu_rho_with_reml",
    "update_parameters_sigma2_nu_rho_with_reml",
    "select_parameters_sigma2_rho_with_remap_power_laws_prior",
    "update_parameters_sigma2_rho_with_remap_power_laws_prior",
    "select_parameters_sigma2_rho_with_remap_logsigma2_prior",
    "update_parameters_sigma2_rho_with_remap_logsigma2_prior",
    "select_parameters_sigma2_rho_with_remap_logsigma2_logrho_prior",
    "update_parameters_sigma2_rho_with_remap_logsigma2_logrho_prior",
    "compute_logrho_min_from_xi",
    # Priors
    "log_prior_jeffreys_variance",
    "log_prior_power_law",
    "log_prior_gaussian_logsigma2",
    "neglog_f_logrho",
    "log_prior_logrho_barrier_linear",
    "log_prior_reference",
    "neg_log_restricted_posterior_power_laws_prior",
    "neg_log_restricted_posterior_logsigma2_prior",
    "neg_log_restricted_posterior_with_logrho_prior",
    "neg_log_restricted_posterior_logsigma2_and_logrho_prior",
    # Bounds
    "empirical_bounds_factory",
]
