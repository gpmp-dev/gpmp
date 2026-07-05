gpmp.core module
================

The ``gpmp.core`` module defines :class:`gpmp.core.Model`, the low-level GPmp
object for exact Gaussian-process / kriging computations. A model stores a mean
callable, a covariance callable, and their parameter vectors. From these
objects it computes predictions, likelihood criteria, leave-one-out quantities,
Fisher-information matrices, and sample paths.

``gpmp.core`` does not choose covariance parameters. Parameter selection belongs
to the :doc:`gpmp.kernel <gpmp.kernel>` module, which builds ML, REML, REMAP,
and related criteria and updates ``model.covparam``. The
:doc:`gpmp.parameter <gpmp.parameter>` module is an optional display and
inspection layer for parameter vectors. :class:`gpmp.core.Model` works with
plain backend arrays.

Mathematical description
------------------------

For one scalar-valued output, GPmp represents observations with a model of the
form

.. math::

   Z(x) = m(x) + Z_0(x),

where ``m`` is the mean component and ``Z_0`` is a centered GP with covariance
function ``k``. The covariance parameters are stored in ``model.covparam``. The
mean parameters, when needed, are stored in ``model.meanparam``.

Backend and shape contract
--------------------------

Inputs and outputs use the active :mod:`gpmp.num` backend unless a method
documents conversion. With the NumPy backend they are NumPy arrays. With the
torch backend they are PyTorch tensors.

The public methods use these shape conventions:

* ``xi``: observation points, shape ``(n, d)``.
* ``zi``: observations, shape ``(n,)`` or ``(n, 1)``. A column vector is
  reshaped to ``(n,)`` by input validation.
* ``xt``: prediction or simulation points, shape ``(m, d)``.
* ``covparam``: one-dimensional covariance-parameter vector.
* ``meanparam``: mean-parameter vector or ``None``.

Methods with ``convert_in=True`` convert inputs through ``gpmp.num.asarray``.
``predict`` returns NumPy arrays by default because ``convert_out=True``.
``loo`` keeps backend arrays by default because ``convert_out=False``.
Conditional sample-path methods return NumPy arrays by default.

Model construction contract
---------------------------

``Model(mean, covariance, meanparam=None, covparam=None, meantype="linear_predictor")``
expects a mean callable, a covariance callable, and parameter vectors.

The mean callable has signature

.. code-block:: python

   mean(x, meanparam)

Its return value depends on ``meantype``:

* ``"zero"``: ``mean`` must be ``None`` and ``meanparam`` is ignored.
* ``"parameterized"``: ``mean(x, meanparam)`` returns mean values with shape
  ``(n,)`` or ``(n, 1)``. Prediction centers observations by this mean and adds
  the mean back at ``xt``.
* ``"linear_predictor"``: ``mean(x, meanparam)`` returns a design matrix
  ``P(x)`` with shape ``(n, q)``. This is the universal / intrinsic kriging
  case. The linear coefficients are eliminated by the kriging equations and by
  the restricted likelihood.

The covariance callable has signature

.. code-block:: python

   covariance(x, y, covparam, pairwise=False)

It returns:

* a covariance matrix with shape ``(n, m)`` when ``pairwise=False``.
* elementwise covariances with shape ``(n,)`` when ``pairwise=True``.
* the self-covariance at ``x`` when ``y is None``.

For backend-independent models, write ``mean`` and ``covariance`` with
``gpmp.num`` operations and constructors, not direct NumPy or torch calls.

Prediction
----------

``predict(xi, zi, xt, return_lambdas=False, zero_neg_variances=True,
convert_in=True, convert_out=True)`` returns the posterior mean and marginal
posterior variance at ``xt``:

.. code-block:: python

   zpm, zpv = model.predict(xi, zi, xt)

``zpm`` and ``zpv`` have shape ``(m,)``. If ``return_lambdas=True``, the method
also returns the kriging weights ``lambda_t`` with shape ``(n, m)``. Negative
posterior variances can appear from roundoff. The method warns and clips them
to zero by default.

Lower-level methods ``kriging_predictor_with_zero_mean`` and
``kriging_predictor`` return kriging weights and posterior variances or
covariances. They are useful when a later computation needs the weights
directly, for example conditioning sample paths.

Leave-one-out diagnostics
-------------------------

``loo(xi, zi, convert_in=True, convert_out=False)`` computes virtual
leave-one-out quantities without solving ``n`` separate model problems:

.. code-block:: python

   zloo, sigma2loo, eloo = model.loo(xi, zi)

The returned arrays have shape ``(n,)``. ``zloo`` contains leave-one-out
predictions, ``sigma2loo`` contains leave-one-out variances, and ``eloo``
contains leave-one-out errors.

Likelihood criteria
-------------------

The likelihood methods evaluate scalar criteria for fixed covariance
parameters:

* ``negative_log_likelihood_zero_mean(covparam, xi, zi)`` for ``meantype="zero"``.
* ``negative_log_likelihood(meanparam, covparam, xi, zi)`` for a
  parameterized mean.
* ``negative_log_restricted_likelihood(covparam, xi, zi)`` for a
  linear-predictor mean.

These methods do not optimize parameters. They are the criteria used by
parameter-selection routines in :doc:`gpmp.kernel <gpmp.kernel>`.

Sample paths
------------

``sample_paths(xt, nb_paths, method="chol", check_result=True)`` draws
unconditional centered GP sample paths at ``xt``. The result has shape
``(m, nb_paths)``. ``method="chol"`` uses a Cholesky factorization and
``method="svd"`` uses an SVD-based square root.

Conditional sample paths are obtained by conditioning unconditional paths with
kriging weights:

* ``conditional_sample_paths`` for ``"zero"`` and ``"linear_predictor"`` mean
  types.
* ``conditional_sample_paths_parameterized_mean`` for ``"parameterized"`` mean
  type.

Both methods take observed values, indices identifying observation and
prediction locations in the unconditional path array, and the kriging-weight
matrix.

Relation to parameter selection
-------------------------------

The core object is intentionally parameter-explicit. It can evaluate
likelihoods at a supplied ``covparam`` and it can predict once
``model.covparam`` has been set. It does not infer which covariance convention
is being used and it does not choose starting points, bounds, priors, or
optimizers. Those responsibilities belong to :doc:`gpmp.kernel <gpmp.kernel>`.

Public method reference
-----------------------

.. automodule:: gpmp.core
   :members:
   :exclude-members: Model

.. autoclass:: gpmp.core.Model
   :members:
   :exclude-members: __repr__, __str__, _ensure_shapes_and_type, _validate_model_mean
