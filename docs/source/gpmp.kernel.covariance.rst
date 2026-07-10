gpmp.kernel covariance functions
================================

Covariance functions accept :mod:`gpmp.num` arrays and covariance-parameter
vectors. They can be passed directly to :class:`gpmp.core.Model`.
``gpmp.parameter`` objects are optional display objects and are not part of the
covariance-function call signature.

The covariance functions documented here define stationary anisotropic
covariances of the form

.. math::

   k_\theta(x, y) = \sigma^2 r_\eta(h_\rho(x, y)),

where :math:`\sigma^2` is the process variance, :math:`\rho_j` are
coordinate lengthscales, :math:`h_\rho` is the scaled Euclidean distance, and
:math:`r_\eta` is a correlation kernel. This is the covariance function used
in kriging / Gaussian-process interpolation; see
:cite:t:`stein1999kriging,chiles1999geostatistics` for covariance choice,
regularity, and lengthscales in spatial interpolation.

Correlation kernels and covariance functions
--------------------------------------------

Correlation kernels take a scaled distance ``h`` and return a correlation
value. They do not include the variance parameter. The public correlation
kernels are ``exponential_kernel``, ``squared_exponential_kernel``,
``matern12_kernel``, ``matern32_kernel``, ``matern52_kernel``,
``maternp_kernel``, and ``matern_kernel``.

Covariance functions take point arrays and a covariance-parameter vector. They
include the process variance and the coordinate scaling. The covariance
functions documented here are ``squared_exponential_covariance``,
``maternp_covariance``, and ``matern_covariance``.

Scaled-distance convention
--------------------------

For anisotropic covariance functions, ``covparam`` stores
``loginvrho_j = -log(rho_j)``. For points
:math:`x, y \in \mathbb{R}^d`, GPmp uses

.. math::

   h_\rho(x, y)
   =
   \left(
      \sum_{j=0}^{d-1}
      \left(\exp(\mathrm{loginvrho}_j)(x_j - y_j)\right)^2
   \right)^{1/2}
   =
   \left(
      \sum_{j=0}^{d-1}
      \left(\frac{x_j - y_j}{\rho_j}\right)^2
   \right)^{1/2}.

The scaled squared distance is

.. math::

   q_\rho(x, y) = h_\rho(x, y)^2.

Thus a larger stored value ``loginvrho_j`` means a shorter lengthscale in
coordinate ``j``. The same convention is used by the fixed-regularity Matérn,
continuous-regularity Matérn, and squared-exponential covariance functions.

Self-covariance matrix functions add a small numerical nugget
:math:`10 \sigma^2 \epsilon_{\mathrm{mach}}` on the diagonal. This is a
linear-algebra safeguard, not an observation-noise model.

Squared-exponential scaling
---------------------------

The squared-exponential kernel follows the same scaling convention as the
Matérn kernels. If ``h`` is the scaled distance, GPmp uses

.. math::

   r_{\mathrm{SE}}(h) = \exp(-h^2).

Equivalently,

.. math::

   k_\theta(x, y)
   =
   \sigma^2 \exp\{-q_\rho(x, y)\}.

GPmp does not use the alternative ``exp(-0.5 * h**2)`` convention. This choice
makes the squared-exponential kernel consistent with the
continuous-regularity Matérn implementation, whose large-``nu`` limit is
``exp(-h**2)`` under the GPmp scaling.

Fixed-regularity Matérn covariance
----------------------------------

``maternp_covariance`` uses the ``sigma2_rho`` convention

``[log(sigma2), -log(rho_0), ..., -log(rho_{d-1})]``.

The regularity is fixed by the integer ``p`` with
:math:`\nu = p + 1/2`. GPmp evaluates the half-integer Matérn correlation as

.. math::

   r_p(h)
   =
   \exp(-2\sqrt{\nu}h)
   \frac{\Gamma(p+1)}{\Gamma(2p+1)}
   \sum_{i=0}^{p}
   \frac{(p+i)!}{i!(p-i)!}
   (4\sqrt{\nu}h)^{p-i},
   \qquad
   \nu = p + \frac{1}{2}.

The closed forms ``matern12_kernel``, ``matern32_kernel``, and
``matern52_kernel`` are provided for the common cases ``p = 0``, ``p = 1``,
and ``p = 2``:

.. math::

   r_{1/2}(h) &= \exp(-\sqrt{2}h), \\
   r_{3/2}(h) &= (1 + \sqrt{6}h)\exp(-\sqrt{6}h), \\
   r_{5/2}(h) &= \left(1 + \sqrt{10}h
                 + \frac{10h^2}{3}\right)\exp(-\sqrt{10}h).

The covariance is then

.. math::

   k_\theta(x, y) = \sigma^2 r_p(h_\rho(x, y)).

Continuous-regularity Matérn covariance
---------------------------------------

``matern_covariance`` uses the ``sigma2_nu_rho`` convention

``[log(sigma2), log(nu), -log(rho_0), ..., -log(rho_{d-1})]``.

Here ``nu`` is optimized or supplied as part of the covariance-parameter vector.
This convention requires an initializer and selection method that know about the
extra ``log(nu)`` component.

For :math:`\nu > 0`, the continuous-regularity Matérn correlation is

.. math::

   r_\nu(h)
   =
   \frac{2^{1-\nu}}{\Gamma(\nu)}
   (2\sqrt{\nu}h)^\nu
   K_\nu(2\sqrt{\nu}h),
   \qquad r_\nu(0)=1,

where :math:`K_\nu` is the modified Bessel function of the second kind.
The covariance is

.. math::

   k_\theta(x, y) = \sigma^2 r_\nu(h_\rho(x, y)).

Under this scaling, :math:`r_\nu(h)` tends to :math:`\exp(-h^2)` as
:math:`\nu \to \infty`, which explains the squared-exponential convention used
in GPmp. The regularity parameter controls mean-square smoothness of the GP and
is a central parameter in Matérn modeling :cite:p:`stein1999kriging`.

The backend-dependent evaluation policy, the Torch derivatives, and the
``nodes``, ``t_max``, and ``large_nu_method`` arguments are documented in
:doc:`gpmp.kernel.matern_numerics`. Normal model construction and parameter
selection use the default ``large_nu_method="auto"`` policy.

Squared-exponential covariance summary
--------------------------------------

``squared_exponential_covariance`` uses the ``sigma2_rho`` convention

``[log(sigma2), -log(rho_0), ..., -log(rho_{d-1})]``.

Under the GPmp distance scaling, the correlation is ``exp(-q)``, where ``q`` is
the scaled squared distance.

Function reference
------------------

exponential_kernel
~~~~~~~~~~~~~~~~~~

.. autofunction:: gpmp.kernel.exponential_kernel
   :no-index:

squared_exponential_kernel
~~~~~~~~~~~~~~~~~~~~~~~~~~

.. autofunction:: gpmp.kernel.squared_exponential_kernel

squared_exponential_covariance
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. autofunction:: gpmp.kernel.squared_exponential_covariance

matern12_kernel
~~~~~~~~~~~~~~~

.. autofunction:: gpmp.kernel.matern12_kernel

matern32_kernel
~~~~~~~~~~~~~~~

.. autofunction:: gpmp.kernel.matern32_kernel

matern52_kernel
~~~~~~~~~~~~~~~

.. autofunction:: gpmp.kernel.matern52_kernel

maternp_kernel
~~~~~~~~~~~~~~

.. autofunction:: gpmp.kernel.maternp_kernel

maternp_covariance
~~~~~~~~~~~~~~~~~~

.. autofunction:: gpmp.kernel.maternp_covariance

matern_kernel
~~~~~~~~~~~~~

.. autofunction:: gpmp.kernel.matern_kernel

matern_covariance
~~~~~~~~~~~~~~~~~

.. autofunction:: gpmp.kernel.matern_covariance
