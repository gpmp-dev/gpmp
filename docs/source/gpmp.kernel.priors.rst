gpmp.kernel priors
==================

Prior terms are used by REMAP parameter selection. Prior functions return
log-prior values. REMAP objective functions combine these prior terms with the
negative restricted likelihood and return a negative log-posterior criterion to
minimize.

The priors documented here operate on covariance-parameter vectors. For the
``sigma2_rho`` convention, the vector is

``[log(sigma2), -log(rho_0), ..., -log(rho_{d-1})]``.

When a prior is expressed in ``logrho = log(rho)``, the value is obtained from
``covparam`` through ``logrho_j = -covparam[j + 1]``.

Basic prior terms
-----------------

``log_prior_jeffreys_variance`` is a variance-only Jeffreys-style term. It is
not the full multivariate Jeffreys prior for all covariance parameters. With
:math:`\ell_\sigma=\log(\sigma^2)=\mathrm{covparam}[0]`, GPmp uses

.. math::

   \log \pi(\theta) = -\lambda_{\mathrm{var}} \ell_\sigma.

For ``lambda_var=1``, this is proportional to :math:`1/\sigma^2`.

``log_prior_power_law`` is a pragmatic power-law regularization term with soft
cutoffs. In the ``sigma2_rho`` convention, write
:math:`u_j=-\log(\rho_j)`. The implemented term has a variance power-law part,
an inverse-lengthscale power-law part, and linear penalties outside prescribed
cutoffs. It is a regularization term, not an objective reference prior.

``log_prior_reference`` computes a Jeffreys-rule/reference-style log prior from
the Fisher information supplied by the model:

.. math::

   \log \pi_{\mathrm{J}}(\theta)
   =
   \frac{1}{2}\log\det I(\theta).

In multiparameter problems, Jeffreys-rule priors and formal reference priors do
not necessarily coincide. See the function docstring for references.

log_prior_jeffreys_variance
~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. autofunction:: gpmp.kernel.log_prior_jeffreys_variance

log_prior_power_law
~~~~~~~~~~~~~~~~~~~

.. autofunction:: gpmp.kernel.log_prior_power_law

log_prior_reference
~~~~~~~~~~~~~~~~~~~

.. autofunction:: gpmp.kernel.log_prior_reference

Gaussian prior on log variance
------------------------------

``log_prior_gaussian_logsigma2`` defines a Gaussian prior on ``log(sigma2)``.
The center is supplied by ``log_sigma2_0``. The scale is calibrated by
``gamma`` and ``sigma2_coverage`` so that the interval
``[sigma2_0 / gamma, sigma2_0 * gamma]`` receives the requested central
Gaussian probability mass.

Let :math:`c` be ``sigma2_coverage`` and
:math:`z_c = \Phi^{-1}((1+c)/2)`. The log-space standard deviation is

.. math::

   s_\sigma = \frac{\log(\gamma)}{z_c}.

The implemented log prior is

.. math::

   \log \pi_{\sigma^2}(\theta)
   =
   -\frac{1}{2}
   \left(
      \frac{\ell_\sigma-\ell_{\sigma,0}}{s_\sigma}
   \right)^2,

up to an additive normalization constant. The default values are
``gamma=1.5`` and ``sigma2_coverage=0.95`` unless changed through
:mod:`gpmp.kernel.prior_defaults`.

log_prior_gaussian_logsigma2
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. autofunction:: gpmp.kernel.log_prior_gaussian_logsigma2

Log-lengthscale barrier and linear penalty
------------------------------------------

The logrho prior prevents degenerate solutions with too-small lengthscales and
also penalizes overly large lengthscales. It is expressed on
``logrho = log(rho)``. The function ``neglog_f_logrho`` returns the elementwise
penalty. ``log_prior_logrho_barrier_linear`` applies this penalty to a
``covparam`` vector and returns the corresponding log-prior value.

``logrho_min`` is a componentwise hard lower bound. ``logrho_0`` is the
componentwise minimum of the penalty. ``alpha`` is the linear right-tail slope.

For each coordinate, define

.. math::

   s_j = \log(\rho_j) - \log(\rho_{\min,j}),
   \qquad
   a_j = \alpha\left(\log(\rho_{0,j})-\log(\rho_{\min,j})\right).

For :math:`s_j>0`, the negative log-prior contribution is

.. math::

   \phi_j(s_j) = -a_j \log(s_j) + \alpha s_j.

For :math:`s_j \leq 0`, the contribution is :math:`+\infty`. The derivative
vanishes at :math:`\log(\rho_j)=\log(\rho_{0,j})`, so ``logrho_0`` is the
componentwise minimum. The log prior returned by
``log_prior_logrho_barrier_linear`` is

.. math::

   \log \pi_\rho(\theta) = -\sum_j \phi_j(s_j).

The default ``alpha`` is ``1.0`` unless changed through
:mod:`gpmp.kernel.prior_defaults`.

neglog_f_logrho
~~~~~~~~~~~~~~~

.. autofunction:: gpmp.kernel.neglog_f_logrho

log_prior_logrho_barrier_linear
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. autofunction:: gpmp.kernel.log_prior_logrho_barrier_linear

REMAP posterior objectives
--------------------------

These functions return negative restricted posterior criteria. They are the
objective functions used by the named REMAP selection methods.

The combined log-variance and log-lengthscale REMAP objective is

.. math::

   J(\theta)
   =
   J_{\mathrm{REML}}(\theta)
   - \log \pi_{\sigma^2}(\theta)
   - \log \pi_\rho(\theta).

The other REMAP objectives are the same construction with only the selected
prior term. The current named REMAP selection methods target the
``sigma2_rho`` covariance-parameter convention. GPmp does not currently provide
a named REMAP method with a prior on the continuous Matérn regularity
:math:`\nu`.

neg_log_restricted_posterior_power_laws_prior
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. autofunction:: gpmp.kernel.neg_log_restricted_posterior_power_laws_prior

neg_log_restricted_posterior_logsigma2_prior
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. autofunction:: gpmp.kernel.neg_log_restricted_posterior_logsigma2_prior

neg_log_restricted_posterior_with_logrho_prior
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. autofunction:: gpmp.kernel.neg_log_restricted_posterior_with_logrho_prior

neg_log_restricted_posterior_logsigma2_and_logrho_prior
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. autofunction:: gpmp.kernel.neg_log_restricted_posterior_logsigma2_and_logrho_prior

Prior defaults and data-derived logrho bounds
---------------------------------------------

Prior defaults are stored in :mod:`gpmp.kernel.prior_defaults`. They are used
when prior hyperparameters are not passed explicitly.

``compute_logrho_min_from_xi`` computes a componentwise lower bound for
``logrho`` from observation points. It combines the smallest positive spacing in
each coordinate with a range-based safeguard.

For coordinate ``j``, the bound is

.. math::

   \log(\rho_{\min,j})
   =
   \max\left\{
      \log(\Delta^{\mathrm{gap}}_j),
      \log(\Delta^{\mathrm{range}}_j f_\rho)
   \right\},

where :math:`\Delta^{\mathrm{gap}}_j` is the smallest positive spacing in
coordinate ``j``, :math:`\Delta^{\mathrm{range}}_j` is the coordinate range,
and :math:`f_\rho` is ``rho_min_range_factor``. The default is
``rho_min_range_factor=1/20``.

For ``select_parameters_sigma2_rho_with_remap_logsigma2_logrho_prior``, prior
anchors are resolved as follows:

* ``prior_log_sigma2_0`` overrides the variance anchor.
* Otherwise the variance anchor is ``covparam0_prior[0]``.
* ``prior_logrho_0`` overrides the lengthscale anchor.
* Otherwise the lengthscale anchor is ``-covparam0_prior[1:]``.
* If ``prior_logrho_min`` is not supplied, it is computed from ``xi`` or from
  ``dataloader.dataset.x_list``.

The optimizer start and the prior anchor are separate roles. Use
``covparam0_init`` for the optimizer start and ``covparam0_prior`` for the
prior anchor when they should differ.

compute_logrho_min_from_xi
~~~~~~~~~~~~~~~~~~~~~~~~~~

.. autofunction:: gpmp.kernel.compute_logrho_min_from_xi

get_default_prior_hyperparameters
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. autofunction:: gpmp.kernel.prior_defaults.get_default_prior_hyperparameters

set_default_prior_hyperparameters
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. autofunction:: gpmp.kernel.prior_defaults.set_default_prior_hyperparameters

Bounds
------

``empirical_bounds_factory`` builds optimizer bounds for parameter-selection
procedures from observation ranges and empirical output variance. It is not a
prior term, but it is part of the parameter-selection API.

empirical_bounds_factory
~~~~~~~~~~~~~~~~~~~~~~~~

.. autofunction:: gpmp.kernel.empirical_bounds_factory
