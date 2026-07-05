Plotting Matérn covariances
===========================

These examples plot Matérn covariance kernels as functions of scaled distance.
The first script uses half-integer regularities, and the second script uses the
``nu``-parameterized Matérn kernel for a range of ``nu`` values.

What this example does
----------------------

``gpmp_example01_materncov.py`` builds a one-dimensional grid of scaled
distances ``h`` and evaluates ``gp.kernel.maternp_kernel(p, abs(h))`` for
several integer values of ``p``. For half-integer Matérn kernels,
``nu = p + 1/2``.

``gpmp_example30_materncov.py`` uses ``gp.kernel.matern_kernel(nu, abs(h))``
for non-integer and integer ``nu`` values. This displays the same Matérn family
without restricting ``nu`` to half-integers.

Increasing ``nu`` produces smoother sample paths and a covariance function that
is flatter near the origin.

Mathematical description
------------------------

The function ``maternp_kernel`` returns the correlation part of a stationary
Matérn covariance for :math:`\nu = p + 1/2`. GPmp evaluates

.. math::

   c_p(h)
   =
   \exp(-2\sqrt{\nu}\,h)
   \frac{\Gamma(p+1)}{\Gamma(2p+1)}
   \sum_{j=0}^{p}
   \frac{(p+j)!}{j!(p-j)!}
   \left(4\sqrt{\nu}\,h\right)^{p-j}.

The ``nu``-parameterized kernel ``matern_kernel`` evaluates

.. math::

   r_\nu(h)
   =
   \frac{2^{1-\nu}}{\Gamma(\nu)}
   (2\sqrt{\nu}h)^\nu
   K_\nu(2\sqrt{\nu}h),
   \qquad r_\nu(0)=1,

where :math:`K_\nu` is the modified Bessel function of the second kind.

The full anisotropic covariance used in later examples has the form

.. math::

   k_\theta(x, x')
   =
   \sigma^2 c_p\left(
       \left\|
       \left(
       (x_0-x'_0)/\rho_0,\ldots,
       (x_{d-1}-x'_{d-1})/\rho_{d-1}
       \right)
       \right\|_2
   \right).

Outputs
-------

All curves are normalized to one at ``h = 0``. The exponential covariance is
obtained at ``nu = 1/2`` and decays sharply away from the origin. Larger ``nu``
values produce stronger local smoothness and a slower initial decay. No
observations or parameter selection are involved.

Functions used
--------------

* ``gp.kernel.maternp_kernel`` evaluates the correlation kernel as a function
  of scaled distance for half-integer regularity.
* ``gp.kernel.matern_kernel`` evaluates the correlation kernel for positive
  regularity ``nu``.
* ``gp.plot.Figure`` is a small Matplotlib wrapper used throughout the
  examples.
* For full covariance matrices with variance and lengthscales, use
  ``gp.kernel.maternp_covariance`` or ``gp.kernel.matern_covariance``.

.. jupyter-execute::
   :hide-code:

   import os
   import sys
   _this_dir = os.path.dirname(os.path.abspath(''))
   _main_dir = os.path.abspath(os.path.join(_this_dir))
   sys.path.append(os.path.join(_main_dir))

Half-integer regularities
-------------------------

.. jupyter-execute:: ../../../examples/gpmp_example01_materncov.py
   :hide-code:

General Matérn regularity
-------------------------

.. jupyter-execute:: ../../../examples/gpmp_example30_materncov.py
   :hide-code:

Script: ``examples/gpmp_example30_materncov.py``

.. literalinclude:: ../../../examples/gpmp_example30_materncov.py
   :language: python
   :linenos:
