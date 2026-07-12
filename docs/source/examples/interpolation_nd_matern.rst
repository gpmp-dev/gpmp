Higher-dimensional interpolation with Matérn regularity selection
=================================================================

This example is the ``matern`` counterpart of :doc:`interpolation_nd`. It uses
``gp.kernel.matern_covariance`` and selects ``nu`` together with the variance
and lengthscales. The illustration uses the Hartmann4 test function with 80
observation points and 1,000 independent test points in :math:`[0,1]^4`.

What this example does
----------------------

The script builds a high-dimensional interpolation workflow for Hartmann4:

* generate observation and test points in :math:`[0,1]^4`,
* build a GP model with a constant mean basis,
* select covariance parameters by REML,
* predict independent test points,
* compute leave-one-out predictions,
* inspect one-dimensional prediction cross sections.

The difference is that this example uses a Matérn covariance with continuous
regularity ``nu`` and selects ``nu`` together with the variance and
lengthscales. The covariance parameter vector is therefore

.. math::

   \theta = \mathrm{covparam}
   =
   \left(
   \log(\sigma^2),
   \log(\nu),
   -\log(\rho_0), \ldots, -\log(\rho_{d-1})
   \right).

Mathematical description
------------------------

The model is

.. math::

   Z(x)=p(x)^\top\beta+Z_0(x),
   \qquad
   Z_0 \sim \mathcal{GP}(0, k_\theta),

with a constant mean basis. The covariance is anisotropic Matérn with selected
regularity ``nu``:

.. math::

   k_\theta(x,x')
   =
   \sigma^2 r_\nu\left(
       \left\|
       \left(
       (x_0-x'_0)/\rho_0,\ldots,
       (x_{d-1}-x'_{d-1})/\rho_{d-1}
       \right)
       \right\|_2
   \right).

The scalar correlation function is

.. math::

   r_\nu(h)
   =
   \frac{2^{1-\nu}}{\Gamma(\nu)}
   (2\sqrt{\nu}h)^\nu
   K_\nu(2\sqrt{\nu}h),
   \qquad r_\nu(0)=1.

Outputs
-------

The diagnosis table reports the selected variance, regularity ``nu``, and
lengthscales.

Note that the call to ``gp.modeldiagnosis.diag`` passes
``"linear_mean_matern_anisotropic"`` as ``model_type``.

The prediction scatter plot, LOO plot, and cross sections have the same
interpretation as in :doc:`interpolation_nd`.

Regularity profile
------------------

The script also plots a one-dimensional cross section of the REML criterion as
a function of ``log(nu)``. This plot checks whether the selected Matérn
regularity is locally identified. A marked minimum means that nearby
regularity values give worse restricted likelihood values. A flat curve means
that several regularities are nearly equivalent for the current observations.

Functions and conventions
-------------------------

* ``gp.kernel.matern_covariance`` evaluates the Matérn covariance with
  ``nu`` as a covariance parameter. Its default numerical policy requires no
  method argument. See :doc:`../gpmp.kernel.matern_numerics` for the NumPy and
  Torch evaluation paths.
* ``gp.kernel.select_parameters_sigma2_nu_rho_with_reml`` selects
  ``[log(sigma2), log(nu), -log(rho_0), ...]`` by REML.
* ``gpmp.parameter.param_from_covparam_sigma2_nu_rho`` is the parameter-display
  helper used by model diagnosis for this covariance convention.
* ``"linear_mean_matern_anisotropic"`` tells diagnosis to use the
  ``sigma2_nu_rho`` display convention.
* ``gp.modeldiagnosis.plot_selection_criterion_crosssections`` plots the REML
  criterion profile with respect to ``log(nu)``.

.. jupyter-execute:: ../../../examples/gpmp_example31_nd_matern.py
   :hide-code:

Script: ``examples/gpmp_example31_nd_matern.py``

.. literalinclude:: ../../../examples/gpmp_example31_nd_matern.py
   :language: python
   :linenos:
