# gpmp/num/__init__.py
# --------------------------------------------------------------
# Author: Emmanuel Vazquez <emmanuel.vazquez@centralesupelec.fr>
# Copyright (c) 2022-2026, CentraleSupelec
# License: GPLv3 (see LICENSE)
# --------------------------------------------------------------
"""
Numerical backend dispatcher for GPmp.

GPmp code uses arrays from the active numerical backend through this module.
With the ``numpy`` backend, arrays are NumPy arrays. With the ``torch``
backend, arrays are PyTorch tensors. Public GPmp functions accept objects
convertible by ``gpmp.num.asarray`` and return arrays from the active backend
unless their own docstring states that they convert outputs to NumPy.

Use this module, usually imported as ``gpmp.num as gnp``, when writing custom
mean functions, covariance functions, criteria, or examples that should work
with both supported backends.
"""

from gpmp.config import init_backend

from . import shared as _shared

_gpmp_backend_ = init_backend()

if _gpmp_backend_ == "numpy":
    from . import numpy_backend as _backend
    from . import matern_numpy as _matern_backend
elif _gpmp_backend_ == "torch":
    from . import torch_backend as _backend
    from . import matern_torch as _matern_backend
else:
    raise RuntimeError(
        "Please set the GPMP_BACKEND environment variable to 'numpy' or 'torch'."
    )

# Re-export backend API.
for _name in dir(_backend):
    if _name.startswith("__"):
        continue
    globals()[_name] = getattr(_backend, _name)

# Re-export backend-specific Matern primitives.
for _name in getattr(_matern_backend, "__all__", ()):
    globals()[_name] = getattr(_matern_backend, _name)

# Re-export backend-independent helpers from shared.py.
get_dtype = _shared.get_dtype
compute_gammaln = _shared.compute_gammaln
derivative_finite_diff = _shared.derivative_finite_diff
try_with_postmortem = _shared.try_with_postmortem
