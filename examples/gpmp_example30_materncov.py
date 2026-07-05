"""Plot Matérn covariance functions for several regularity values.

This example uses the ``nu``-parameterized Matérn kernel
``gp.kernel.matern_kernel``. It complements ``gpmp_example01_materncov.py``,
which uses the half-integer Matérn kernel ``gp.kernel.maternp_kernel``.

Author: Emmanuel Vazquez <emmanuel.vazquez@centralesupelec.fr>
Copyright (c) 2022-2026, CentraleSupelec
License: GPLv3 (see LICENSE)
"""

import gpmp as gp
import gpmp.num as gnp
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap


def main():
    h = gnp.linspace(-2.0, 2.0, 2000)
    h_abs = gnp.abs(h)
    nu_values = [0.25, 0.5, 1.0, 1.5, 2.5, 5.0, 20.0]

    fig = gp.plot.Figure(figsize=(7.0, 4.5))
    cmap = LinearSegmentedColormap.from_list(
        "matern_blue_teal",
        ["#1f2a5c", "#255c99", "#1f8a9b", "#53b58f"],
    )
    denom = max(len(nu_values) - 1, 1)

    for i, nu in enumerate(nu_values):
        r = gp.kernel.matern_kernel(nu, h_abs)
        color = cmap(i / denom)
        fig.plot(h, r, color=color, linewidth=2.2, label=rf"$\nu={nu:g}$")

    fig.title("Matérn covariances for several regularity values")
    fig.xlabel("h")
    fig.ylabel(r"$r_\nu(|h|)$")
    fig.legend(title="Regularity")
    fig.show(grid=True)


if __name__ == "__main__":
    main()
