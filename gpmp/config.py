# gpmp/config.py
# --------------------------------------------------------------
# Author: Emmanuel Vazquez <emmanuel.vazquez@centralesupelec.fr>
# Copyright (c) 2022-2026, CentraleSupelec
# License: GPLv3 (see LICENSE)
# --------------------------------------------------------------
"""
config.py — Global configuration for GPmp.

This module defines a process-wide configuration object for GPmp.

Responsibilities
----------------
- Store runtime configuration (backend, dtype, device, seed, caches, logger).
- Store process-local Torch Matérn dispatch profiles.
- Detect and initialize the numerical backend before gpmp.num is loaded.
- Expose a small API to query/update configuration values.

Backend selection
-----------------
The backend is determined in the following order:
1) Explicit environment variable GPMP_BACKEND (accepted: 'torch', 'numpy').
2) Automatic detection: use 'torch' if available, otherwise fallback to 'numpy'.

The selected backend is stored in GPMP_BACKEND to keep downstream imports
consistent within the process.

Dtype handling
--------------
GPmp is configured to use float64 only.

The portable dtype specification is stored in GPMP_DTYPE and in
`config.dtype`. It must resolve to 'float64'. The backend-specific dtype
object is resolved inside gpmp.num at import time and stored in
`config.dtype_resolved`.

Notes
-----
- Functions that change backend or dtype must be called before gpmp.num is
  loaded to take effect for that process.
"""

import os
import logging
import importlib.metadata
from importlib.util import find_spec

# Read version from VERSION file
_version_file = os.path.join(os.path.dirname(__file__), "..", "VERSION")
try:
    with open(os.path.abspath(_version_file), "r") as f:
        __version__ = f.read().strip()
except OSError:
    try:
        __version__ = importlib.metadata.version("gpmp")
    except importlib.metadata.PackageNotFoundError:
        __version__ = "0.0.0"


def _normalize_dtype_spec(dtype) -> str:
    """
    Normalize a dtype specification to 'float64' (float32 is rejected).

    Accepts strings ('float64', 'torch.float64', 'np.float64', 'double', ...),
    python float, numpy/torch dtype objects (by string form), etc.
    """
    if dtype is None or dtype is float:
        return "float64"

    s = dtype.lower() if isinstance(dtype, str) else str(dtype).lower()

    # Reject float32 explicitly (even if user passes torch/np dtype objects).
    if "float32" in s or s.endswith("f4") or s.endswith("32"):
        raise ValueError("GPmp supports float64 only (float32 is not supported).")

    if "float64" in s or "double" in s or s.endswith("f8") or s.endswith("64"):
        return "float64"

    raise ValueError("dtype must resolve to float64")


def _normalize_backend_spec(backend) -> str:
    if backend is None:
        return None
    if not isinstance(backend, str):
        raise ValueError("backend must be a string")
    b = backend.lower()
    if b == "jax":
        raise ValueError("backend must be 'numpy' or 'torch' (jax is not supported)")
    if b not in ("numpy", "torch"):
        raise ValueError("backend must be 'numpy' or 'torch'")
    return b


class _MaternTorchDispatchConfig:
    """Process-local dispatch settings for Torch Matérn evaluation."""

    _VALID_MODES = ("global", "nu_buckets")

    def __init__(self):
        self._mode = "global"
        self.calibrated_num_threads = 1
        self.global_value_min_numel = 8192
        self.global_gradient_min_numel = 8192
        self.nu_bucket_upper_bounds = (2.0, 10.0, 30.0, 50.0, 70.0)
        self.bucket_value_min_numel = (8192, 8192, 8192, 4096, 4096)
        self.bucket_gradient_min_numel = (8192, 8192, 4096, 4096, 4096)

    @property
    def mode(self):
        return self._mode

    @mode.setter
    def mode(self, value):
        if value not in self._VALID_MODES:
            raise ValueError(
                "matern_torch_dispatch.mode must be 'global' or 'nu_buckets'."
            )
        self._mode = value

    @staticmethod
    def _validate_threshold(value, name):
        if value is None:
            return None
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"{name} must be None or a positive integer.")
        return value

    def update_profiles(
        self,
        *,
        calibrated_num_threads,
        global_value_min_numel,
        global_gradient_min_numel,
        nu_bucket_upper_bounds,
        bucket_value_min_numel,
        bucket_gradient_min_numel,
    ):
        """Replace both dispatch profiles after validating the complete update."""

        if (
            isinstance(calibrated_num_threads, bool)
            or not isinstance(calibrated_num_threads, int)
            or calibrated_num_threads <= 0
        ):
            raise ValueError("calibrated_num_threads must be a positive integer.")

        upper_bounds = tuple(float(value) for value in nu_bucket_upper_bounds)
        if not upper_bounds or any(
            left >= right for left, right in zip(upper_bounds, upper_bounds[1:])
        ):
            raise ValueError(
                "nu_bucket_upper_bounds must be a nonempty increasing sequence."
            )
        if upper_bounds[-1] != 70.0:
            raise ValueError("The last nu bucket upper bound must be 70.0.")

        value_thresholds = tuple(bucket_value_min_numel)
        gradient_thresholds = tuple(bucket_gradient_min_numel)
        if len(value_thresholds) != len(upper_bounds) or len(
            gradient_thresholds
        ) != len(upper_bounds):
            raise ValueError(
                "Each Matérn dispatch bucket must have value and gradient thresholds."
            )

        global_value = self._validate_threshold(
            global_value_min_numel, "global_value_min_numel"
        )
        global_gradient = self._validate_threshold(
            global_gradient_min_numel, "global_gradient_min_numel"
        )
        value_thresholds = tuple(
            self._validate_threshold(value, "bucket_value_min_numel")
            for value in value_thresholds
        )
        gradient_thresholds = tuple(
            self._validate_threshold(value, "bucket_gradient_min_numel")
            for value in gradient_thresholds
        )

        self.calibrated_num_threads = calibrated_num_threads
        self.global_value_min_numel = global_value
        self.global_gradient_min_numel = global_gradient
        self.nu_bucket_upper_bounds = upper_bounds
        self.bucket_value_min_numel = value_thresholds
        self.bucket_gradient_min_numel = gradient_thresholds

    def __repr__(self):
        return (
            f"<_MaternTorchDispatchConfig mode={self.mode!r}, "
            f"calibrated_num_threads={self.calibrated_num_threads}, "
            f"global_value_min_numel={self.global_value_min_numel}, "
            f"global_gradient_min_numel={self.global_gradient_min_numel}>"
        )


class _GPMPConfig:
    def __init__(self):
        self.version = __version__
        self.backend = None

        # Portable dtype spec (resolved inside gpmp.num).
        env_dtype = os.environ.get("GPMP_DTYPE", "float64")
        self.dtype = _normalize_dtype_spec(env_dtype)

        # Backend-specific dtype object resolved at gpmp.num import time.
        self.dtype_resolved = None

        self.device = "cpu"
        self.seed = 1234
        self.caches = {}
        self.matern_torch_dispatch = _MaternTorchDispatchConfig()

        # Logger lives in config
        self.logger = logging.getLogger("gpmp")
        if not self.logger.handlers:
            h = logging.StreamHandler()
            h.setFormatter(logging.Formatter("[%(levelname)s] %(message)s"))
            self.logger.addHandler(h)
        log_level_name = os.environ.get("GPMP_LOG_LEVEL", "INFO").upper()
        self.logger.setLevel(getattr(logging, log_level_name, logging.INFO))

    def __str__(self):
        return (
            f"GPMPConfig("
            f"version={self.version}, "
            f"backend={self.backend}, "
            f"dtype={self.dtype}, "
            f"dtype_resolved={self.dtype_resolved}, "
            f"device={self.device}, "
            f"seed={self.seed}, "
            f"matern_dispatch_mode={self.matern_torch_dispatch.mode}, "
            f"caches={list(self.caches.keys())})"
        )

    def __repr__(self):
        return (
            f"<GPMPConfig "
            f"version={self.version!r}, "
            f"backend={self.backend!r}, "
            f"dtype={self.dtype!r}, "
            f"dtype_resolved={self.dtype_resolved!r}, "
            f"device={self.device!r}, "
            f"seed={self.seed!r}, "
            f"matern_dispatch_mode={self.matern_torch_dispatch.mode!r}, "
            f"caches={list(self.caches.keys())}>"
        )

    def update(self, **kwargs):
        # Validate known sensitive fields to avoid inconsistent state.
        if "backend" in kwargs:
            kwargs["backend"] = _normalize_backend_spec(kwargs["backend"])
            if kwargs["backend"] is not None:
                os.environ["GPMP_BACKEND"] = kwargs["backend"]

        if "dtype" in kwargs:
            kwargs["dtype"] = _normalize_dtype_spec(kwargs["dtype"])
            os.environ["GPMP_DTYPE"] = kwargs["dtype"]
            # dtype_resolved must be recomputed by gpmp.num after import.
            kwargs.setdefault("dtype_resolved", None)

        for k, v in kwargs.items():
            setattr(self, k, v)
        return self

    def clear_caches(self, name=None):
        if name is None:
            self.caches.clear()
        else:
            self.caches.pop(name, None)


_config = _GPMPConfig()


def get_config():
    return _config


def _detect_backend():
    env = os.environ.get("GPMP_BACKEND")
    if env is not None:
        env = env.lower()
    if env == "jax":
        raise RuntimeError(
            "The 'jax' backend is no longer supported. "
            "Please set GPMP_BACKEND to 'numpy' or 'torch'."
        )
    if env in ("numpy", "torch"):
        return env
    if find_spec("torch") is not None:
        return "torch"
    return "numpy"


def init_backend():
    """Idempotent. Detect and store backend, set env for downstream imports."""
    if _config.backend is None:
        backend = _detect_backend()
        _config.backend = backend
        os.environ["GPMP_BACKEND"] = backend
    return _config.backend


def set_backend(backend: str):
    """Set the backend value before ``gpmp.num`` is loaded."""
    backend = _normalize_backend_spec(backend)
    _config.backend = backend
    os.environ["GPMP_BACKEND"] = backend


def get_backend():
    """Return current backend; triggers detection if not set."""
    return _config.backend or init_backend()


def set_dtype(dtype):
    """
    Set portable dtype spec (float64 only).

    Must be called before ``gpmp.num`` is loaded to take effect.
    """
    spec = _normalize_dtype_spec(dtype)
    _config.dtype = spec
    _config.dtype_resolved = None
    os.environ["GPMP_DTYPE"] = spec


def set_device(device):
    _config.device = device


def clear_caches(name=None):
    _config.clear_caches(name)


def get_logger():
    return _config.logger


def set_log_level(level):
    _config.logger.setLevel(level)
