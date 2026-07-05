"""
Demonstrates ReMAP-based GP parameter selection, posterior sampling,
and visualization of a 1D Gaussian process model.

Author: Emmanuel Vazquez <emmanuel.vazquez@centralesupelec.fr>
Copyright (c) 2022-2026, CentraleSupelec
License: GPLv3 (see LICENSE)
"""

import gpmp.num as gnp
import gpmp as gp
from gpmp.mcmc.param_posterior import (
    sample_from_selection_criterion_mh,
    sample_from_selection_criterion_nuts,
)
import matplotlib.pyplot as plt
from matplotlib import interactive


def generate_data():
    """
    Data generation.

    Returns
    -------
    tuple
        (xt, zt): target data
        (xi, zi): input dataset
    """
    dim = 1
    nt = 200
    box = [[-1], [1]]
    xt = gp.misc.designs.regulargrid(dim, nt, box)
    zt = gp.misc.testfunctions.twobumps(xt)

    ni = 8
    xi = gp.misc.designs.ldrandunif(dim, ni, box)
    zi = gp.misc.testfunctions.twobumps(xi)

    return xt, zt, xi, zi


def constant_mean(x, param):
    return gnp.ones((x.shape[0], 1))


def kernel(x, y, covparam, pairwise=False):
    p = 3
    return gp.kernel.maternp_covariance(x, y, p, covparam, pairwise)


def visualize_results(xt, zt, xi, zi, zpm, zpv):
    """
    Visualize the results using gp.plot.plotutils (a matplotlib wrapper).

    Parameters
    ----------
    xt : numpy.ndarray
        Target x values
    zt : numpy.ndarray
        Target z values
    xi : numpy.ndarray
        Input x values
    zi : numpy.ndarray
        Input z values
    zpm : numpy.ndarray
        Posterior mean
    zpv : numpy.ndarray
        Posterior variance
    """
    fig = gp.plot.Figure(isinteractive=True)
    fig.plot(xt, zt, "k", linewidth=1, linestyle=(0, (5, 5)))
    fig.plotdata(xi, zi)
    fig.plotgp(xt, zpm, zpv, colorscheme="simple")
    fig.xylabels("$x$", "$z$")
    fig.title("Posterior GP with parameters selected by ReMAP")
    fig.show(grid=True, xlim=[-1.0, 1.0], legend=True, legend_fontsize=9)


def main():
    xt, zt, xi, zi = generate_data()

    model = gp.core.Model(constant_mean, kernel)

    # Automatic selection of parameters using ReMAP
    model, info = (
        gp.kernel.select_parameters_sigma2_rho_with_remap_logsigma2_logrho_prior(
            model, xi, zi, info=True
        )
    )
    gp.modeldiagnosis.diag(
        model, "linear_mean_maternp_anisotropic", info, xi, zi
    )

    # Prediction
    zpm, zpv = model.predict(xi, zi, xt)

    sampler = "nuts"  # "mh" or "nuts"
    n_chains = 4
    nuts_init_box = None
    if hasattr(info, "bounds") and info.bounds is not None:
        nuts_init_box = [
            [b[0] for b in info.bounds],
            [b[1] for b in info.bounds],
        ]

    if sampler == "mh":
        samples, _sampler_state = sample_from_selection_criterion_mh(
            info,
            n_steps_total=10_000,
            burnin_period=5_000,
            n_chains=n_chains,
            show_progress=True,
        )
    elif sampler == "nuts":
        samples, _sampler_state = sample_from_selection_criterion_nuts(
            info,
            num_samples=500,
            num_warmup=1_000,
            n_chains=n_chains,
            init_box=nuts_init_box,
            progress=True,
        )
    else:
        raise ValueError("Unknown sampler. Use 'mh' or 'nuts'.")

    # Visualization
    print("\nVisualization")
    print("-------------")
    interactive(True)
    plot_likelihood_cross_sections = True
    plot_likelihood_2d_profile = True
    if plot_likelihood_cross_sections:
        gp.modeldiagnosis.plot_selection_criterion_crosssections(
            info=info, delta=0.6, param_names=["log(sigma^2)", "log(1/rho)"]
        )
    if plot_likelihood_2d_profile:
        gp.modeldiagnosis.plot_selection_criterion_sigma_rho(
            model, info, criterion_name="log posterior"
        )

    plt.scatter(
        gnp.log10(gnp.exp(samples[0, :, 0] / 2)),
        gnp.log10(gnp.exp(-samples[0, :, 1])),
        alpha=0.2,
    )

    visualize_results(xt, zt, xi, zi, zpm, zpv)


if __name__ == "__main__":
    main()
