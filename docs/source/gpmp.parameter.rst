gpmp.parameter module
=====================

The ``gpmp.parameter`` module provides structured objects around
covariance-parameter vectors. It assigns names, paths, normalizations, and
display metadata to parameters, especially in reports and model-container code.

These objects sit on top of the lower-level GPmp API. The core model and
kernel routines remain independent from them: they accept plain arrays for
covariance parameters and do not require ``Param`` objects.

The module is a display and inspection layer for covariance vectors. Direct
calls to :mod:`gpmp.core` and :mod:`gpmp.kernel` use plain arrays and do not
require ``Param`` objects.

Normalization convention
------------------------

``Param`` stores normalized values. The supported normalizations are:

* ``"none"``: stored value equals physical value.
* ``"log"``: stored value is ``log(value)``.
* ``"log_inv"``: stored value is ``-log(value)``.

For the ``sigma2_rho`` layout,
``param_from_covparam_anisotropic(covparam)`` interprets
``covparam = [log(sigma2), -log(rho_0), ..., -log(rho_{d-1})]`` and attaches
display names ``sigma2``, ``rho_0``, ...

For the ``matern`` ``sigma2_nu_rho`` layout,
``param_from_covparam_sigma2_nu_rho(covparam)`` interprets
``covparam = [log(sigma2), log(nu), -log(rho_0), ..., -log(rho_{d-1})]`` and
attaches display names ``sigma2``, ``nu``, ``rho_0``, ...

Access patterns
---------------

Use ``get_by_name`` for a named scalar, ``get_by_path`` for hierarchical
groups, and ``denormalized_values`` to inspect physical values. Bounds stored
in ``Param`` are metadata for display and diagnostics. They are not enforced by
:class:`Param` itself.

.. automodule:: gpmp.parameter
   :members:
