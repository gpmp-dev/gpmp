# gpmp/core/model.py
# --------------------------------------------------------------
# Author: Emmanuel Vazquez <emmanuel.vazquez@centralesupelec.fr>
# Copyright (c) 2022-2026, CentraleSupelec
# License: GPLv3 (see LICENSE)
# --------------------------------------------------------------
"""
Low-level Gaussian-process model object for GPmp.

This module defines :class:`Model`, which stores mean and covariance callables
and delegates prediction, likelihood, leave-one-out, Fisher-information, and
sample-path computations to the numerical routines in :mod:`gpmp.core`.
"""
import warnings
import gpmp.num as gnp

from . import kriging
from . import loo
from . import likelihood
from . import linalg
from . import fisher
from . import sample_paths as sample_paths
from . import utils


class Model:
    """Low-level exact Gaussian-process / kriging model.

    ``Model`` stores a mean callable, a covariance callable, and their
    parameter vectors. It does not select covariance parameters. Selection
    routines in :mod:`gpmp.kernel` can update ``covparam``. The core model then
    evaluates likelihoods, predictions, leave-one-out quantities, and sample
    paths for those parameter values.

    Attributes
    ----------
    mean : callable or None
        Mean callable with signature ``mean(x, meanparam)``. For
        ``meantype="zero"``, ``mean`` must be ``None``. For
        ``meantype="parameterized"``, it returns mean values. For
        ``meantype="linear_predictor"``, it returns the design matrix
        ``P(x)`` used by universal / intrinsic kriging.
    covariance : callable
        Covariance callable with signature
        ``covariance(x, y, covparam, pairwise=False)``. It returns a
        covariance matrix when ``pairwise=False`` and elementwise
        covariances when ``pairwise=True``.
    meanparam : array_like, optional
        Parameter vector passed to the mean callable.
    covparam : array_like, optional
        One-dimensional covariance-parameter vector passed to the covariance
        callable.
    meantype : str, optional
        Mean handling mode: ``"zero"``, ``"parameterized"``, or
        ``"linear_predictor"``.

    Notes
    -----
    Public methods use the active :mod:`gpmp.num` backend. Inputs are expected
    to follow the common GPmp convention ``xi.shape == (n, d)``,
    ``zi.shape == (n,)`` or ``(n, 1)``, and ``xt.shape == (m, d)``.

    Main public methods:

    - ``predict``: posterior mean and variance at target points.
    - ``loo``: leave-one-out predictions via virtual cross-validation.
    - ``negative_log_likelihood_zero_mean``: negative log-likelihood
      with zero mean.
    - ``negative_log_likelihood``: negative log-likelihood with given
      mean.
    - ``negative_log_restricted_likelihood``: REML criterion with a
      linear predictor.
    - ``norm_k_sqrd_with_zero_mean``: RKHS norm ``z^T K^{-1} z`` for the
      zero-mean case.
    - ``norm_k_sqrd``: RKHS norm with a linear predictor.
    - ``k_inverses``: returns ``z^T K^{-1} z``, ``K^{-1} 1``, and
      ``K^{-1} z``.
    - ``fisher_information``: finite-difference Fisher information.
    - ``fisher_information_cpd``: Fisher information in contrast space.
    - ``fisher_information_torch``: Fisher information via second-order
      differentiation.
    - ``sample_paths``: unconditional GP sample paths on target points.
    - ``conditional_sample_paths``: conditioning by kriging.
    - ``conditional_sample_paths_parameterized_mean``: conditioning with
      a parameterized mean.

    Examples
    --------
    >>> import gpmp as gp
    >>> import gpmp.num as gnp
    >>> mean = lambda x, meanparam: meanparam[0] + meanparam[1] * x.reshape(-1)
    >>> def covariance(x, y, covparam, pairwise=False):
    ...     p = 0  # smoothness index for Matern nu=3/2
    ...     return gp.kernel.maternp_covariance(x, y, p, covparam, pairwise)
    >>> model = gp.core.Model(
    ...     mean, covariance, meanparam=gnp.array([0.5, 0.2]),
    ...     covparam=gnp.array([1.0, 0.1]), meantype="parameterized")
    >>> xi = gnp.array([0.0, 1.0, 2.0, 3.0, 5.0]).reshape(-1, 1)
    >>> zi = gnp.array([0.0, 1.2, 2.5, 4.2, 4.3])
    >>> xt = gnp.linspace(0.0, 5.0, 11).reshape(-1, 1)
    >>> zt_mean, zt_var = model.predict(xi, zi, xt)
    """

    def __init__(
        self,
        mean,
        covariance,
        meanparam=None,
        covparam=None,
        meantype="linear_predictor",
    ):
        """Initialize a low-level GPmp model.

        Parameters
        ----------
        mean : callable
            Mean callable. For ``meantype="zero"``, pass ``None``.
        covariance : callable
            Covariance callable.
        meanparam : array_like, optional
            Mean-parameter vector passed to ``mean``.
        covparam : array_like, optional
            Covariance-parameter vector passed to ``covariance``.
        meantype : str, optional
            Mean handling mode: ``"zero"``, ``"parameterized"``, or
            ``"linear_predictor"``.
        """
        utils.validate_model_mean(meantype, mean, meanparam)
        self.meantype = meantype
        self.mean = mean
        self.meanparam = meanparam
        self.covparam = covparam
        self.covariance = covariance

    def __repr__(self):
        output = str("<gpmp.core.Model object> " + hex(id(self)))
        return output

    def __str__(self):
        if self.meantype == "zero":
            mean_desc = "Zero Mean"
        else:
            try:
                mean_desc = self.mean.__name__
            except AttributeError:
                mean_desc = str(self.mean)
        try:
            cov_desc = self.covariance.__name__
        except AttributeError:
            cov_desc = str(self.covariance)
        return (
            f"GP Model:\n"
            f"  Mean Type: {self.meantype}\n"
            f"  Mean Function: {mean_desc}\n"
            f"  Mean Parameters: {self.meanparam}\n"
            f"  Covariance Function: {cov_desc}\n"
            f"  Covariance Parameters: {self.covparam}"
        )

    # ------------------------------------------------------------------
    # Kriging predictors (delegating to gpmp.core.kriging)
    # ------------------------------------------------------------------
    def kriging_predictor_with_zero_mean(self, xi, xt, return_type=0):
        """Compute kriging weights for a zero-mean model.

        Parameters
        ----------
        xi : array_like, shape (n, d)
            Observation points.
        xt : array_like, shape (m, d)
            Prediction points.
        return_type : {-1, 0, 1}, optional
            If ``-1``, return no posterior variance. If ``0``, return
            marginal posterior variances. If ``1``, return the full posterior
            covariance matrix.

        Returns
        -------
        lambda_t : array_like, shape (n, m)
            Kriging weights.
        zt_posterior_variance : array_like or None
            Posterior variances, posterior covariance matrix, or ``None``.
        """
        return kriging.kriging_predictor_with_zero_mean(self, xi, xt, return_type)

    def kriging_predictor(self, xi, xt, return_type=0):
        """Compute kriging weights for a linear-predictor mean.

        Parameters
        ----------
        xi : array_like, shape (n, d)
            Observation points.
        xt : array_like, shape (m, d)
            Prediction points.
        return_type : {-1, 0, 1}, optional
            If ``-1``, return no posterior variance. If ``0``, return
            marginal posterior variances. If ``1``, return the full posterior
            covariance matrix.

        Returns
        -------
        lambda_t : array_like, shape (n, m)
            Kriging weights.
        zt_posterior_variance : array_like or None
            Posterior variances, posterior covariance matrix, or ``None``.
        """
        return kriging.kriging_predictor(self, xi, xt, return_type)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def predict(
        self,
        xi,
        zi,
        xt,
        return_lambdas=False,
        zero_neg_variances=True,
        convert_in=True,
        convert_out=True,
    ):
        """Compute posterior mean and marginal variance at target points.

        Parameters
        ----------
        xi : array_like, shape (n, d)
            Observation points in input space.
        zi : array_like, shape (n,) or (n, 1)
            Observations at ``xi``.
        xt : array_like, shape (m, d)
            Prediction points.
        return_lambdas : bool, optional
            If True, also return the kriging weights.
        zero_neg_variances : bool, optional
            If True, replace negative posterior variances by zero after
            issuing a warning. Small negative values can occur from numerical
            roundoff.
        convert_in : bool, optional
            If True, convert inputs with ``gpmp.num.asarray``.
        convert_out : bool, optional
            If True, convert posterior mean and variance to NumPy arrays.

        Returns
        -------
        z_posterior_mean : array_like, shape (m,)
            Posterior mean at ``xt``.
        z_posterior_variance : array_like, shape (m,)
            Marginal posterior variance at ``xt``.
        lambda_t : array_like, shape (n, m), optional
            Kriging weights, returned only when ``return_lambdas=True``.

        Notes
        -----
        The mean is handled according to ``meantype``:

        - ``"zero"``: zero-mean kriging.
        - ``"linear_predictor"``: universal / intrinsic kriging.
        - ``"parameterized"``: observations are centered by
          ``mean(xi, meanparam)`` before zero-mean kriging, then
          ``mean(xt, meanparam)`` is added back to the posterior mean.
        """
        # Step 1: Prepare the data.
        xi, zi, xt = utils.ensure_shapes_and_type(
            xi=xi, zi=zi, xt=xt, convert=convert_in
        )
        # Step 2: Select the kriging predictor and adjust for mean.
        zi_centered, zt_prior_mean, lambda_t, zt_posterior_variance = (
            kriging.select_predictor(self, xi, zi, xt)
        )
        # Step 3: Postprocessing: ensure nonnegative variances.
        if gnp.any(zt_posterior_variance < 0.0):
            warnings.warn(
                "Negative variances detected. Consider using jitter.",
                RuntimeWarning,
            )
        if zero_neg_variances:
            zt_posterior_variance = gnp.maximum(zt_posterior_variance, 0.0)
        # Step 4: Compute the posterior mean.
        zt_posterior_mean = (
            gnp.einsum("i..., i...", lambda_t, zi_centered) + zt_prior_mean
        )
        # Optional: convert outputs to numpy arrays.
        if convert_out:
            zt_posterior_mean = gnp.to_np(zt_posterior_mean)
            zt_posterior_variance = gnp.to_np(zt_posterior_variance)
        if return_lambdas:
            return (zt_posterior_mean, zt_posterior_variance, lambda_t)
        return (zt_posterior_mean, zt_posterior_variance)

    def loo(self, xi, zi, convert_in=True, convert_out=False):
        """Compute virtual leave-one-out predictions and errors.

        The computation uses the virtual cross-validation formula. It does not
        refit the model ``n`` times.

        Parameters
        ----------
        xi : array_like, shape (n, d)
            Observation points.
        zi : array_like, shape (n,) or (n, 1)
            Observations at ``xi``.
        convert_in : bool, optional
            If True, convert inputs with ``gpmp.num.asarray``.
        convert_out : bool, optional
            If True, convert outputs to NumPy arrays.

        Returns
        -------
        zloo : array_like, shape (n,)
            Leave-one-out predictions at ``xi``.
        sigma2loo : array_like, shape (n,)
            Leave-one-out variances.
        eloo : array_like, shape (n,)
            Leave-one-out prediction errors.
        """
        xi_, zi_, _ = utils.ensure_shapes_and_type(xi=xi, zi=zi, convert=convert_in)
        zloo, sigma2loo, eloo = loo.loo(self, xi_, zi_)
        if convert_out:
            zloo = gnp.to_np(zloo)
            sigma2loo = gnp.to_np(sigma2loo)
            eloo = gnp.to_np(eloo)
        return zloo, sigma2loo, eloo

    # ------------------------------------------------------------------
    # Likelihoods and algebraic norms (delegating to gpmp.core.likelihood/algebra)
    # ------------------------------------------------------------------
    def negative_log_likelihood_zero_mean(self, covparam, xi, zi):
        """Evaluate the negative log-likelihood for a zero-mean model.

        Parameters
        ----------
        covparam : array_like, shape (p,)
            Covariance-parameter vector.
        xi : array_like, shape (n, d)
            Observation points.
        zi : array_like, shape (n,)
            Observations at ``xi``.

        Returns
        -------
        nll : scalar
            Negative log-likelihood value.
        """
        return likelihood.negative_log_likelihood_zero_mean(self, covparam, xi, zi)

    def negative_log_likelihood(self, meanparam, covparam, xi, zi):
        """Evaluate the negative log-likelihood with a parameterized mean.

        Parameters
        ----------
        meanparam : array_like
            Mean-parameter vector.
        covparam : array_like, shape (p,)
            Covariance-parameter vector.
        xi : array_like, shape (n, d)
            Observation points.
        zi : array_like, shape (n,)
            Observations at ``xi``.

        Returns
        -------
        nll : scalar
            Negative log-likelihood value.
        """
        return likelihood.negative_log_likelihood(self, meanparam, covparam, xi, zi)

    def negative_log_restricted_likelihood(self, covparam, xi, zi):
        """Evaluate the negative restricted log-likelihood.

        This criterion is defined for ``meantype="linear_predictor"``. It
        eliminates the linear mean coefficients through contrasts and evaluates
        the likelihood in contrast space.

        Parameters
        ----------
        covparam : array_like, shape (p,)
            Covariance-parameter vector.
        xi : array_like, shape (n, d)
            Observation points.
        zi : array_like, shape (n,)
            Observations at ``xi``.

        Returns
        -------
        L : scalar
            Negative log-restricted likelihood value.
        """
        return likelihood.negative_log_restricted_likelihood(self, covparam, xi, zi)

    def norm_k_sqrd_with_zero_mean(self, xi, zi, covparam):
        """Compute ``z^T K^{-1} z`` for the zero-mean case.

        Parameters
        ----------
        xi : array_like, shape (n, d)
            Observation points.
        zi : array_like, shape (n,)
            Observations at ``xi``.
        covparam : array_like, shape (p,)
            Covariance-parameter vector.

        Returns
        -------
        norm_sqrd : scalar
            Squared covariance-induced norm.
        """
        return linalg.norm_k_sqrd_with_zero_mean(self, xi, zi, covparam)

    def k_inverses(self, xi, zi, covparam):
        """Compute selected quantities involving the inverse covariance matrix.

        Parameters
        ----------
        xi : array_like, shape (n, d)
            Observation points.
        zi : array_like, shape (n,)
            Observations at ``xi``.
        covparam : array_like, shape (p,)
            Covariance-parameter vector.

        Returns
        -------
        zTKinvz : scalar
            Value of ``z^T K^{-1} z``.
        Kinv1 : array_like, shape (n,)
            Value of ``K^{-1} 1``.
        Kinvz : array_like, shape (n,)
            Value of ``K^{-1} z``.
        """
        return linalg.k_inverses(self, xi, zi, covparam)

    def norm_k_sqrd(self, xi, zi, covparam):
        """Compute the contrast-space squared norm for a linear predictor.

        Parameters
        ----------
        xi : array_like, shape (n, d)
            Observation points.
        zi : array_like, shape (n,) or (n, 1)
            Observations at ``xi``.
        covparam : array_like, shape (p,)
            Covariance-parameter vector.

        Returns
        -------
        norm_sqrd : scalar
            Squared norm after eliminating the linear predictor.
        """
        return linalg.norm_k_sqrd(self, xi, zi, covparam)

    # ------------------------------------------------------------------
    # Fisher information (delegating to gpmp.core.fisher)
    # ------------------------------------------------------------------
    def fisher_information(self, xi, covparam=None, epsilon=1e-3):
        """Compute Fisher information by finite differences.

        Parameters
        ----------
        xi : array_like, shape (n, d)
            Observation points.
        covparam : array_like, shape (p,), optional
            Covariance-parameter vector. If ``None``, use ``self.covparam``.
        epsilon : float, optional
            Central finite-difference step.

        Returns
        -------
        fisher_info : array_like, shape (p, p)
            Fisher information matrix.

        Notes
        -----
        This method differentiates the covariance matrix with respect to
        covariance parameters by central finite differences. It is expensive
        when the number of covariance parameters is large.
        """
        return fisher.fisher_information(self, xi, covparam=covparam, epsilon=epsilon)

    def fisher_information_cpd(self, xi, covparam=None, epsilon=1e-3):
        """Compute Fisher information with the CPD contrast-space route.

        If the mean is of type "linear_predictor", the information is computed
        in contrast space. Otherwise, the standard SPD formula with the
        covariance matrix is used.

        Parameters
        ----------
        xi : array_like, shape (n, d)
            Observation points.
        covparam : array_like, shape (p,), optional
            Covariance-parameter vector. If ``None``, use ``self.covparam``.
        epsilon : float, optional
            Central finite-difference step.

        Returns
        -------
        I : array_like, shape (p, p)
            Fisher information matrix.
        """
        return fisher.fisher_information_cpd(
            self, xi, covparam=covparam, epsilon=epsilon
        )

    def fisher_information_torch(self, xi, covparam):
        """Compute Fisher information using torch second-order differentiation.

        This method requires the torch backend.
        """
        return fisher.fisher_information_torch(self, xi, covparam)

    # ------------------------------------------------------------------
    # Sampling (delegating to gpmp.core.sample_paths)
    # ------------------------------------------------------------------
    def sample_paths(self, xt, nb_paths, method="chol", check_result=True):
        """Draw unconditional centered GP sample paths at target points.

        Parameters
        ----------
        xt : array_like, shape (m, d)
            Points where sample paths are evaluated.
        nb_paths : int
            Number of sample paths to generate.
        method : {"chol", "svd"}, optional
            Matrix factorization used to draw paths. ``"chol"`` uses a
            Cholesky factorization. ``"svd"`` uses an SVD-based square root.
        check_result : bool, optional
            If True, check the Cholesky factorization result.

        Returns
        -------
        ztsim : array_like, shape (m, nb_paths)
            Unconditional centered sample paths.
        """
        return sample_paths.sample_paths(
            self, xt, nb_paths, method=method, check_result=check_result
        )

    def conditional_sample_paths(
        self, ztsim, xi_ind, zi, xt_ind, lambda_t, convert_out=True
    ):
        """Condition sample paths by kriging.

        The unconditional path array ``ztsim`` must contain rows for both the
        observation locations and the conditional simulation locations.
        ``xi_ind`` and ``xt_ind`` identify those rows. The matrix
        ``lambda_t`` is usually obtained from ``predict(..., return_lambdas=True)``
        or ``kriging_predictor``.

        Parameters
        ----------
        ztsim : array_like, shape (n_all, nb_paths)
            Unconditional sample paths.
        xi_ind : array_like, shape (n,)
            Row indices of observation locations in ``ztsim``.
        zi : array_like, shape (n,) or (n, 1)
            Observations.
        xt_ind : array_like, shape (m,)
            Row indices of conditional simulation locations in ``ztsim``.
        lambda_t : array_like, shape (n, m)
            Kriging weights.
        convert_out : bool, optional
            If True, convert output to a NumPy array.

        Returns
        -------
        ztsimc : array_like, shape (m, nb_paths)
            Conditional sample paths.

        Notes
        -----
        This method is for ``meantype="zero"`` and
        ``meantype="linear_predictor"``. It implements conditioning by
        kriging as described in Chiles and Delfiner (1999).
        """
        return sample_paths.conditional_sample_paths(
            self, ztsim, xi_ind, zi, xt_ind, lambda_t, convert_out=convert_out
        )

    def conditional_sample_paths_parameterized_mean(
        self, ztsim, xi, xi_ind, zi, xt, xt_ind, lambda_t, convert_out=True
    ):
        """Condition sample paths for a parameterized mean.

        Parameters
        ----------
        ztsim : array_like, shape (n_all, nb_paths)
            Unconditional sample paths.
        xi : array_like, shape (n, d)
            Observation points.
        xi_ind : array_like, shape (n,)
            Row indices of observation locations in ``ztsim``.
        zi : array_like, shape (n,) or (n, 1)
            Observations at ``xi``.
        xt : array_like, shape (m, d)
            Conditional simulation points.
        xt_ind : array_like, shape (m,)
            Row indices of conditional simulation locations in ``ztsim``.
        lambda_t : array_like, shape (n, m)
            Kriging weights.
        convert_out : bool, optional
            If True, convert output to a NumPy array.

        Returns
        -------
        ztsimc : array_like, shape (m, nb_paths)
            Conditional sample paths adjusted for ``mean(x, meanparam)``.
        """
        return sample_paths.conditional_sample_paths_parameterized_mean(
            self, ztsim, xi, xi_ind, zi, xt, xt_ind, lambda_t, convert_out=convert_out
        )

    # ------------------------------------------------------------------
    # Convenience wrappers to internal helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _ensure_shapes_and_type(*, xi=None, zi=None, xt=None, convert=True):
        """Validate and adjust shapes/types of input arrays."""
        return utils.ensure_shapes_and_type(xi=xi, zi=zi, xt=xt, convert=convert)

    @staticmethod
    def _validate_model_mean(meantype, mean, meanparam):
        """Validate model initialization inputs."""
        return utils.validate_model_mean(meantype, mean, meanparam)
