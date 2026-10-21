- 0.9.39 large-order Matérn correction and documentation updates
  * num/matern_numpy.py: use the uniform large-order expansion for scalar nu >= 70
  * tests/test_matern.py: add NumPy large-order accuracy and method-selection checks
  * examples: use Hartmann4 for Matérn regularity selection and standardize prediction plots
  * docs: explain large-order evaluation, continuous Matérn regularity, covariance extensibility, and package scope

- 0.9.38 continuous Matérn, parameter selection, and numerical updates
  * kernel/matern.py: add continuous-regularity Matérn covariance functions
  * num/matern_*.py: add NumPy and differentiable Torch numerical paths
  * num/matern_recurrence_torch.py: add reduced-order value and derivative recurrences
  * num/matern_torch.py: add calibrated global and smoothness-bucket dispatch
  * kernel: reorganize initialization and named parameter-selection methods
  * kernel/squared_exponential.py: add squared-exponential covariance functions
  * examples: add Matérn covariance and regularity-selection examples
  * misc/designs.py: use the global GPmp seed for randomized designs
  * core/likelihood.py and num/torch_backend.py: preserve programming errors and handle linear-algebra failures explicitly
  * num/numpy_backend.py: accept tuple shapes in rand and randn
  * docs: expand the API reference, tutorial, examples, and Matérn numerical documentation
  * tests: add Matérn, likelihood, design, dataloader, parameter, and kernel coverage

- 0.9.37 packaging and installed-version fix
  * gpmp/__init__.py: read installed package metadata when VERSION is absent
  * config.py: read installed package metadata when VERSION is absent
  * packaging: prepare PyPI release with corrected installed __version__

- 0.9.36 documentation, packaging and sampling updates
  * mcmc: add SVGD parameter-sampling prototype and improve MCMC corrections
  * num: add like-array helpers
  * parameter: move parameter helpers into gpmp.parameter
  * plot/plotutils.py: improve cross-section plotting
  * modeldiagnosis/report.py: polish diagnostics documentation
  * config.py: expose log-level environment setting
  * docs: add and improve Sphinx documentation, examples, and README links
  * packaging: restrict published package contents and add PyPI publishing workflow

- 0.9.35 prior defaults and remap robustness updates
  * kernel/parameter_selection.py: add logrho_min safeguard and improve REMAP prior handling
  * kernel/priors.py: centralize prior-default hyperparameters plumbing
  * kernel: improve prior specification and related API consistency
  * mcmc/mh.py: expose log_target traces for posterior-sampling diagnostics
  * num/torch_backend.py: support scalar calls in rand / randn
  * kernel/parameter_selection.py: improve REMAP logsigma2/logrho docstrings

- 0.9.34 parameter selection and torch random updates
  * parameter_selection.py: stop masking programming errors during optimization
  * torch_backend.py: fix rand/randn shape forwarding compatibility

- 0.9.33 num/mcmc/core updates
  * split num backend into gpmp/num package (numpy_backend, torch_backend, shared)
  * improve MCMC and parameter-posterior sampling workflows (MH/NUTS/SMC)
  * reorganize core linear-algebra helpers (merge algebra.py into linalg.py)
  * update kernel parameter-selection/prior plumbing and modeldiagnosis wording
  * refresh examples and README

- 0.9.32 dataloader and parameter selection updates
  * parameter_selection.py: expose batches_per_eval in high-level API
  * dataloader.py: enable full-dataset batch mode
  * testfunctions.py: add ishigami test function
  * normalize file headers and reorganize files

- 0.9.31 reorganize modules, improve performance, backend cleanup
  * plotutils: reorganize into dedicated gpmp.plot package
    - New API: gp.plot.Figure(), gp.plot.plot_loo(), gp.plot.crosssections()
    - Backward compatible: gpmp.misc.plotutils still accessible
  * modeldiagnosis: reorganize into dedicated gpmp.modeldiagnosis package  
  * num.py: performance improvements and bug fixes
  * num.py: fix dtype handling across backends
  * num.py: add type hinting for better code clarity
  * num.py: narrow selection-criterion exceptions to linalg errors
  * remove JAX backend support (deprecated)
  * fix various typos
  * update all examples to use new plot API

- 0.9.30 reorganize project layout
  * restructure package organization for better maintainability

- 0.9.27 use a a global config object
- 0.9.26 improve bound management
- 0.9.25 dataloader implementation + several improvements
- 0.9.24 update smc code
- 0.9.23 update mcmc code and implement Fisher information matrix
- 0.9.22 implement sampling from posterior
- 0.9.21 bug correction introduced in v0.9.20 about computation of posterior variance
- 0.9.20 update num.py to implement functions needed in gpmp-contrib
- 0.9.19 introduce 'DifferentiableFunction' to encapsulate gradient computation, code enhancement
- 0.9.18 small improvements in kernel.py and num.py
- 0.9.17 refactor parameter selection procedures for more general selection criteria support
- 0.9.16 changes in core.py, num.py about  Cholesky factorization
- 0.9.15 mid-2024 version
- 0.9.10 add documentation, unit tests, torch 
- 0.9.0 -> 0.9.5 alpha versions based on JAX
