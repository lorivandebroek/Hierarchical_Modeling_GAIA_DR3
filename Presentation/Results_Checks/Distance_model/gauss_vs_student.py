"""Distance Model, Gaussian vs Student-t likelihood: cluster depths and parallax fits, in the slide style.

Same content as the two notebook figures in distance_model/distance_model.ipynb ("Cluster depths" and the per-cluster
parallax fits), redrawn at the size they take on the slides:
- depths.png: posterior median and central 95% interval of R_c per cluster (nearest left), both pooled models, with
  the population median 10^mu as a dashed line and its 95% interval shaded, and the median half-number radius r50 of the nine clusters in the
  Gaia DR3 catalogue of Hunt & Reffert 2023 (gold) for comparison.
- parallax_fits.png: measured parallaxes per cluster against the predicted parallax distribution of both models,
  N or t_nu around omega_c with scale sqrt(s_c^2 + sigma_i^2), averaged over the cluster's stars (median and 90% band
  over posterior draws). Window: median +- 8 robust widths of the measured parallaxes, as in the notebook.

    python Presentation/Results_Checks/Distance_model/gauss_vs_student.py
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import scipy.stats as ss
from matplotlib.legend_handler import HandlerTuple
from matplotlib.patches import Patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # shared modules in Results_Checks/
import style  # noqa: E402
from models import fit_all, load_data  # noqa: E402

OUT = Path(__file__).resolve().parent / "figures"
SIZE = (11.8, 4.4)   # inches, the figure frame on the slide
MODELS = [("distance_gauss_pooled", "Gaussian", style.DECK_RED, False),
          ("distance_t_pooled", "Student-t", style.DECK_GREEN, True)]
# Literature: radius containing half the members (projected, pc), Gaia DR3 catalogue of Hunt & Reffert 2023,
# A&A 673, A114 (r50pc in VizieR J/A+A/673/A114), for the nine clusters of this sample
R50_HR23 = {"Melotte_22": 2.70, "Melotte_20": 4.21, "NGC_2632": 3.24, "NGC_6475": 3.25, "NGC_6633": 3.14,
            "NGC_2516": 3.17, "NGC_752": 3.01, "NGC_3532": 3.31, "NGC_2682": 2.48}


def depths(d, fits, figsize=SIZE, path=None):
    fig, ax = plt.subplots(figsize=figsize)
    x = np.arange(d.n)
    for k, (key, label, colour, _) in enumerate(MODELS):
        post = fits[key]
        lo, med, hi = np.percentile(post["R_c"][:, d.order], [2.5, 50, 97.5], axis=0)
        pop_lo, pop, pop_hi = 10 ** np.percentile(post["mu"], [2.5, 50, 97.5])
        ax.axhspan(pop_lo, pop_hi, color=colour, alpha=0.12, lw=0, zorder=1)
        ax.axhline(pop, color=colour, lw=1.6, ls=(0, (3.5, 3.5)), zorder=2)
        ax.text(-0.5, pop * 1.04, f"population median {pop:.1f} pc", color=colour,
                fontsize=10, ha="left", va="bottom")
        ax.errorbar(x + (k - 0.5) * 0.22, med, yerr=[med - lo, hi - med], fmt="o", ms=7, lw=1.8, capsize=0,
                    color=colour, label=f"{label} likelihood", zorder=3)
    lit = np.median(list(R50_HR23.values()))
    ax.axhline(lit, color=style.GOLD_DARK, lw=1.6, ls=(3.5, (3.5, 3.5)), zorder=2,   # dashes fill the gaps of the others
               label=f"Literature: typical cluster radius {lit:.1f} pc (Hunt & Reffert 2023)")
    ax.set_yscale("log")
    style.plain_log_axis(ax.yaxis)
    ax.set_ylim(1.2, 90)
    ax.set_xlim(-0.6, d.n - 0.4)
    ax.set_xticks(x, [d.label(j).replace("  ·  ", "\n") for j in d.order], fontsize=10.5)
    ax.tick_params(axis="x", length=0)
    ax.set_ylabel(r"Line-of-sight depth  $R_c$  [pc]")
    ax.grid(axis="y", color=style.HAIR, lw=0.7)
    ax.set_axisbelow(True)
    handles, labels = ax.get_legend_handles_labels()
    bands = tuple(Patch(color=colour, alpha=0.25, lw=0) for _, _, colour, _ in MODELS)
    ax.legend(handles[1:] + handles[:1] + [bands], labels[1:] + labels[:1] + ["95% bands"], loc="upper left",
              ncol=4, fontsize=10.5, handler_map={tuple: HandlerTuple(ndivide=None, pad=0.2)})
    fig.tight_layout()
    fig.savefig(path or OUT / "depths.png")
    plt.close(fig)


def depths_column(d, fits, figsize, path):
    """The depth figure turned sideways for a single journal column: one row per cluster (nearest at the top),
    depth on the horizontal axis; same content as depths()."""
    fig, ax = plt.subplots(figsize=figsize)
    y = np.arange(d.n)[::-1]
    for k, (key, label, colour, _) in enumerate(MODELS):
        post = fits[key]
        lo, med, hi = np.percentile(post["R_c"][:, d.order], [2.5, 50, 97.5], axis=0)
        pop_lo, pop, pop_hi = 10 ** np.percentile(post["mu"], [2.5, 50, 97.5])
        ax.axvspan(pop_lo, pop_hi, color=colour, alpha=0.12, lw=0, zorder=1)
        ax.axvline(pop, color=colour, lw=1.6, ls=(0, (3.5, 3.5)), zorder=2)
        ax.text(pop * 1.06, d.n - 0.35, f"{pop:.1f} pc", color=colour, fontsize=10, ha="left", va="bottom")
        ax.errorbar(med, y + (0.5 - k) * 0.3, xerr=[med - lo, hi - med], fmt="o", ms=6.5, lw=1.8, capsize=0,
                    color=colour, label=f"{label} likelihood", zorder=3)
    lit = np.median(list(R50_HR23.values()))
    ax.axvline(lit, color=style.GOLD_DARK, lw=1.6, ls=(3.5, (3.5, 3.5)), zorder=2,   # dashes fill the gaps of the others
               label=f"Hunt & Reffert (2023): {lit:.1f} pc")
    ax.set_xscale("log")
    style.plain_log_axis(ax.xaxis)
    ax.set_xlim(1.2, 60)
    ax.set_ylim(-0.6, d.n + 0.25)
    ax.set_yticks(y, [d.label(j).replace("  ·  ", " · ") for j in d.order], fontsize=10.5)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel(r"Line-of-sight depth  $R_c$  [pc]")
    ax.grid(axis="x", color=style.HAIR, lw=0.7)
    ax.set_axisbelow(True)
    handles, labels = ax.get_legend_handles_labels()
    bands = tuple(Patch(color=colour, alpha=0.25, lw=0) for _, _, colour, _ in MODELS)
    ax.legend(handles[1:] + handles[:1] + [bands], labels[1:] + labels[:1] + ["Population median, 95% band"],
              loc="lower center", bbox_to_anchor=(0.5, 1.06), ncol=2, fontsize=10,
              handler_map={tuple: HandlerTuple(ndivide=None, pad=0.2)})
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def predicted_density(d, post, c, grid, student_t, n_draws=200, seed=1):
    """(draws, grid): predicted parallax density of cluster c, averaged over its stars (notebook code)."""
    idx = np.random.default_rng(seed).choice(len(post["omega_clust"]), n_draws, replace=False)
    omega = post["omega_clust"][idx, c]
    s = omega**2 * post["R_c"][idx, c] / 1000
    err = d.plx_err[d.idx == c]
    scale = np.sqrt(s[:, None, None] ** 2 + err[None, None, :] ** 2)
    z = (grid[None, :, None] - omega[:, None, None]) / scale
    pdf = ss.t.pdf(z, post["nu"][idx][:, None, None]) if student_t else ss.norm.pdf(z)
    return (pdf / scale).mean(axis=2)


def parallax_fits(d, fits):
    fig, axes = plt.subplots(3, 3, figsize=SIZE)
    for ax, c in zip(axes.ravel(), d.order):
        plx = d.plx[d.idx == c]
        centre = np.median(plx)
        width = 1.4826 * np.median(np.abs(plx - centre))
        lo, hi = centre - 8 * width, centre + 8 * width
        grid = np.linspace(lo, hi, 400)
        bins = np.linspace(lo, hi, 41)
        ax.hist(plx, bins=bins, weights=np.full(plx.size, 1 / (plx.size * np.diff(bins)[0])),
                color=style.DECK_LIGHT, edgecolor="white", lw=0.4)
        for key, _, colour, student_t in MODELS:
            q_lo, q_med, q_hi = np.percentile(predicted_density(d, fits[key], c, grid, student_t), [5, 50, 95], axis=0)
            ax.fill_between(grid, q_lo, q_hi, color=colour, alpha=0.25, lw=0)
            ax.plot(grid, q_med, color=colour, lw=1.6)
        ax.set_xlim(lo, hi)
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="x", labelsize=8.5, pad=1.5)
        ax.text(0.02, 0.95, d.label(c), transform=ax.transAxes, va="top", fontsize=9.5, color=style.INK,
                fontweight="bold")
    for ax in axes[-1]:
        ax.set_xlabel(r"Parallax  $\varpi$  [mas]", fontsize=10)
    handles = [Patch(color=style.DECK_LIGHT, label="Measured parallaxes")] + \
              [plt.Line2D([], [], color=colour, lw=2, label=f"{label} model (median, 90% band)")
               for _, label, colour, _ in MODELS]
    fig.legend(handles=handles, loc="upper center", ncol=3, fontsize=10.5, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.93), h_pad=0.6, w_pad=1.2)
    fig.savefig(OUT / "parallax_fits.png")
    plt.close(fig)


def main():
    style.apply()
    OUT.mkdir(exist_ok=True)
    d = load_data()
    fits = fit_all(d)
    depths(d, fits)
    parallax_fits(d, fits)
    for key, label, _, _ in MODELS:
        print(f"{label:<10s} population median depth {10 ** np.median(fits[key]['mu']):.1f} pc")
    print(f"Figures written to {OUT}")


if __name__ == "__main__":
    main()
