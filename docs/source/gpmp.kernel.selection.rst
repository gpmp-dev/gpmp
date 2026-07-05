gpmp.kernel parameter selection
===============================

Parameter-selection functions optimize covariance parameters for a
:class:`gpmp.core.Model`. They use :mod:`gpmp.num` arrays and update
``model.covparam``. Functions that optimize a parameterized constant mean also
update ``model.meanparam``.

The selection functions operate on the model

.. math::

   Z(x) = m(x) + Z_0(x),
   \qquad
   \operatorname{Cov}(Z_0(x), Z_0(y)) = k_\theta(x,y).

The covariance matrix at observation points is denoted :math:`K_\theta`.
For ``linear_predictor`` means, :math:`P` denotes the mean design matrix and
:math:`W` denotes an orthonormal contrast matrix satisfying :math:`P^T W = 0`.

Likelihood objectives
---------------------

The following functions return scalar objective values to minimize over
covariance parameters.

``negative_log_likelihood_zero_mean``
    Negative log-likelihood for a centered GP. With :math:`z \in \mathbb{R}^n`,
    the objective is

    .. math::

       J_{\mathrm{ML},0}(\theta)
       =
       \frac{1}{2}
       \left(
          n \log(2\pi)
          + \log |K_\theta|
          + z^T K_\theta^{-1} z
       \right).

``negative_log_likelihood``
    Negative log-likelihood for a GP whose mean is parameterized by
    ``model.mean`` and ``model.meanparam``. If
    :math:`m_\beta=(m(x_1;\beta),\ldots,m(x_n;\beta))^T`, the quadratic term
    becomes

    .. math::

       (z-m_\beta)^T K_\theta^{-1} (z-m_\beta).

``negative_log_restricted_likelihood``
    Negative restricted log-likelihood. This criterion is used when the mean is
    a linear predictor with unknown coefficients. Instead of evaluating the
    likelihood of :math:`z` after estimating these coefficients, REML evaluates
    the likelihood of contrasts that do not depend on them.

    Let :math:`W` be the orthonormal contrast matrix introduced above. Since
    :math:`P^T W = 0`, the vector :math:`W^T z` removes the component of the
    observations explained by the columns of :math:`P`. Under the GP model, the
    contrast vector has covariance

    .. math::

       G_\theta = W^T K_\theta W.

    GPmp computes the negative log-likelihood of this :math:`(n-q)`-dimensional
    Gaussian vector:

    .. math::

       J_{\mathrm{REML}}(\theta)
       =
       \frac{1}{2}
       \left(
          (n-q)\log(2\pi)
          + \log |W^T K_\theta W|
          + (W^T z)^T (W^T K_\theta W)^{-1} (W^T z)
       \right),

    where :math:`q` is the number of columns of :math:`P`. The term
    :math:`n-q` is the number of independent contrasts left after removing the
    :math:`q` mean degrees of freedom. This is the restricted likelihood
    interpretation used in REML and intrinsic / universal kriging; see
    :cite:t:`stein1999kriging`.

    The associated generalized residual quadratic form can also be written
    :math:`z^T Q_\theta z`, with

    .. math::

       Q_\theta =
       K_\theta^{-1}
       -
       K_\theta^{-1} P
       (P^T K_\theta^{-1} P)^{-1}
       P^T K_\theta^{-1}.

For REMAP methods, the optimized criterion is

.. math::

   J_{\mathrm{REMAP}}(\theta)
   =
   J_{\mathrm{REML}}(\theta) - \log \pi(\theta),

where :math:`\pi(\theta)` is the prior or regularization term documented in
:doc:`gpmp.kernel.priors`. :cite:t:`petit2023parameter` compares ML, REML, and
REMAP parameter-selection criteria in GP interpolation.

negative_log_likelihood_zero_mean
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. autofunction:: gpmp.kernel.negative_log_likelihood_zero_mean

negative_log_likelihood
~~~~~~~~~~~~~~~~~~~~~~~

.. autofunction:: gpmp.kernel.negative_log_likelihood

negative_log_restricted_likelihood
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. autofunction:: gpmp.kernel.negative_log_restricted_likelihood

Generic selection functions
---------------------------

Generic functions connect a scalar criterion to SciPy optimizers. They are the
lowest-level public selection interface. They are useful when the criterion is
not one of the named ML, REML, or REMAP procedures.
They do not infer the covariance-parameter convention from the covariance
callable. The caller must provide an initial covariance vector, or pass an
initialization procedure matching the covariance convention.

``make_selection_criterion_with_gradient`` builds four callables from a scalar
criterion: value evaluation, value evaluation before a gradient call, gradient
evaluation, and a no-gradient value evaluation.

``autoselect_parameters`` minimizes a scalar criterion from an initial vector.
``select_parameters_with_criterion`` and ``update_parameters_with_criterion``
wrap this optimizer around a :class:`gpmp.core.Model`.

make_selection_criterion_with_gradient
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. autofunction:: gpmp.kernel.make_selection_criterion_with_gradient

autoselect_parameters
~~~~~~~~~~~~~~~~~~~~~

.. autofunction:: gpmp.kernel.autoselect_parameters

select_parameters_with_criterion
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. autofunction:: gpmp.kernel.select_parameters_with_criterion

update_parameters_with_criterion
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. autofunction:: gpmp.kernel.update_parameters_with_criterion

Reading selection method names
------------------------------

Named methods are defined in :mod:`gpmp.kernel.parameter_selection_methods` and
re-exported by :mod:`gpmp.kernel`. Their names state the covariance-parameter
convention and the criterion.

Named methods bind three choices that must be consistent: the covariance
parameter convention, the initialization procedure, and the objective function.
They are the recommended entry points when using one of GPmp's standard
covariance conventions.

``sigma2_rho``
    ``covparam = [log(sigma2), -log(rho_0), ..., -log(rho_{d-1})]``.

``sigma2_nu_rho``
    ``covparam = [log(sigma2), log(nu), -log(rho_0), ..., -log(rho_{d-1})]``.

``constant_mean_with_ml``
    Optimize one parameterized constant mean and the covariance parameters by
    maximum likelihood. The model must have ``meantype == "parameterized"``.

``with_reml``
    Optimize covariance parameters by minimizing the negative restricted
    log-likelihood.

``with_remap``
    Optimize covariance parameters by minimizing a negative restricted
    posterior criterion. REMAP methods use prior anchors such as
    ``covparam0_prior`` or explicit prior centers.

For example, ``select_parameters_sigma2_rho_with_reml`` means: compute or use a
``sigma2_rho`` initial covariance vector, minimize the negative restricted
log-likelihood, and store the selected covariance vector in ``model.covparam``.

``select_*`` methods use an explicit initial vector when provided. ``update_*``
methods use existing model parameters as the optimizer start when available.

Named ML methods
----------------

select_parameters_sigma2_rho_constant_mean_with_ml
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. autofunction:: gpmp.kernel.select_parameters_sigma2_rho_constant_mean_with_ml

update_parameters_sigma2_rho_constant_mean_with_ml
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. autofunction:: gpmp.kernel.update_parameters_sigma2_rho_constant_mean_with_ml

select_parameters_sigma2_nu_rho_constant_mean_with_ml
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. autofunction:: gpmp.kernel.select_parameters_sigma2_nu_rho_constant_mean_with_ml

update_parameters_sigma2_nu_rho_constant_mean_with_ml
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. autofunction:: gpmp.kernel.update_parameters_sigma2_nu_rho_constant_mean_with_ml

Named REML methods
------------------

select_parameters_sigma2_rho_with_reml
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. autofunction:: gpmp.kernel.select_parameters_sigma2_rho_with_reml

update_parameters_sigma2_rho_with_reml
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. autofunction:: gpmp.kernel.update_parameters_sigma2_rho_with_reml

select_parameters_sigma2_nu_rho_with_reml
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. autofunction:: gpmp.kernel.select_parameters_sigma2_nu_rho_with_reml

update_parameters_sigma2_nu_rho_with_reml
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. autofunction:: gpmp.kernel.update_parameters_sigma2_nu_rho_with_reml

Named REMAP methods
-------------------

The current named REMAP methods use the ``sigma2_rho`` convention. They differ
by the prior terms added to the restricted likelihood.

``covparam0`` is a shared fallback for the optimizer start and prior anchor.
When those roles must differ, pass ``covparam0_init`` for the optimizer start
and ``covparam0_prior`` for the prior anchor. For the log-variance and logrho
REMAP method, explicit prior centers ``prior_log_sigma2_0`` and
``prior_logrho_0`` override the corresponding values derived from
``covparam0_prior``.

select_parameters_sigma2_rho_with_remap_power_laws_prior
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. autofunction:: gpmp.kernel.select_parameters_sigma2_rho_with_remap_power_laws_prior

update_parameters_sigma2_rho_with_remap_power_laws_prior
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. autofunction:: gpmp.kernel.update_parameters_sigma2_rho_with_remap_power_laws_prior

select_parameters_sigma2_rho_with_remap_logsigma2_prior
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. autofunction:: gpmp.kernel.select_parameters_sigma2_rho_with_remap_logsigma2_prior

update_parameters_sigma2_rho_with_remap_logsigma2_prior
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. autofunction:: gpmp.kernel.update_parameters_sigma2_rho_with_remap_logsigma2_prior

select_parameters_sigma2_rho_with_remap_logsigma2_logrho_prior
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. autofunction:: gpmp.kernel.select_parameters_sigma2_rho_with_remap_logsigma2_logrho_prior

update_parameters_sigma2_rho_with_remap_logsigma2_logrho_prior
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. autofunction:: gpmp.kernel.update_parameters_sigma2_rho_with_remap_logsigma2_logrho_prior

Dataloader support
------------------

Several initialization and selection functions accept either explicit arrays or
a dataloader. Arrays are the direct interface. Dataloaders are useful when the
criterion is evaluated from batches of observations. A dataloader must provide
batches compatible with :mod:`gpmp.num` and the selected criterion. See
:doc:`gpmp.dataloader` for the dataloader API.
