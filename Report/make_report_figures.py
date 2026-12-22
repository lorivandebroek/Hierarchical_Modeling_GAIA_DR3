"""Figures of the written report (BSTAT group report), in the report's format.

The analysis is done in the model notebooks (section "Additional Analysis" at the end of each); their last cell
writes the results plotted here to the model folder's results_*/ folder. This script only plots, as vector PDFs drawn at
about 1.5x their printed width and scaled down in LaTeX, so 11 pt plot text prints at about 7.5 pt. Every number
quoted in the report (Table I, Bayes factors, p-values, pooling weights) is printed by the notebooks.

    figures/rv_bayes_factor.pdf    radial_velocity/results_rv/bayes_factor_rv.json
    figures/metallicity_ppc.pdf    Metallicity Model/results_mh/ppc.npz
    figures/distance_depths.pdf    distance_model/results_dist/depths.npz
    figures/pooling_at_a_glance.pdf  the three results_*/pooling.npz (report version of the presentation figure)
    figures/pooling.pdf            the three results_*/pooling.npz (via Presentation/pooling_figures.py)

    python Report/make_report_figures.py
"""

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "Presentation"))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.legend_handler import HandlerTuple  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

import pooling_figures  # noqa: E402
import style  # noqa: E402

OUT = Path(__file__).resolve().parent / "figures"
COLUMN, PAGE = 5.2, 10.6   # drawing widths [in]; printed at 3.4 in (column) and 7.1 in (page)


def load(path):
    if not (REPO / path).exists():
        raise SystemExit(f"{path} not found: run the section 'Additional Analysis' of that model's notebook first.")
    return json.loads((REPO / path).read_text()) if path.endswith(".json") else np.load(REPO / path)


# --------------------------------------------------------------------------------------------- radial velocity
WIDTHS = [1.0, 2.0, 3.0, 5.0, 10.0, 20.0]
BANDS = [(0, 1, "weak"), (1, 3, "positive"), (3, 5, "strong"), (5, 100, "very strong")]
SHADES = ["#FFFFFF", "#F1F4F8", "#E3E9F1", "#D3DCE8"]


def kass_raftery(ax, top):
    """Grey evidence bands of Kass & Raftery (1995) on the ln B scale, labelled on the right of the axes."""
    for (lo, hi, name), c in zip(BANDS, SHADES):
        ax.axhspan(lo, hi, color=c, lw=0, zorder=0)
        ax.axhspan(-hi, -lo, color=c, lw=0, zorder=0)
        ax.text(1.02, (lo + min(hi, top)) / 2, name, transform=ax.get_yaxis_transform(), va="center",
                fontsize=9, color=style.SLATE)
    ax.text(1.02, 1.0, "Kass–Raftery\nscale", transform=ax.transAxes, va="top", fontsize=8, style="italic",
            color=style.GREY)


def rv_figure(path="radial_velocity/results_rv/bayes_factor_rv.json"):
    """Top: ln B pooled vs unpooled against the hyperprior width. Bottom: the two log evidences; the gold gap
    between them is ln B."""
    z = load(path)
    lz_p = np.array([z[f"pooled w={w:g}"][0] for w in WIDTHS])
    lz_u = np.array([z[f"unpooled w={w:g}"][0] for w in WIDTHS])
    lnb = lz_p - lz_u

    fig, (top_ax, bottom) = plt.subplots(2, 1, figsize=(COLUMN, 6.6))
    top = max(lnb) + 3
    kass_raftery(top_ax, top)
    top_ax.axhline(0, color=style.INK, lw=0.9)
    top_ax.plot(WIDTHS, lnb, "o-", color=style.MODEL_COLOURS["rv"], ms=7, lw=2, zorder=3)
    for w, b in zip(WIDTHS, lnb):
        top_ax.annotate(f"{b:+.1f}", (w, b), xytext=(0, 10), textcoords="offset points", ha="center", fontsize=10,
                        color=style.INK)
    top_ax.set_ylabel(r"$\ln B = \ln Z_{\mathrm{pooled}} - \ln Z_{\mathrm{unpooled}}$")
    top_ax.set_title("Pooled vs unpooled (same $w$)", fontsize=12)
    top_ax.set_ylim(-3.0, top)

    k5, k20 = WIDTHS.index(5.0), WIDTHS.index(20.0)
    per_doubling = lambda lz: (lz[k20] - lz[k5]) / np.log2(20 / 5)      # noqa: E731
    bottom.fill_between(WIDTHS, lz_u, lz_p, color=style.GOLD, alpha=0.35, lw=0, zorder=1, label=r"gap $= \ln B$")
    bottom.plot(WIDTHS, lz_p, "o-", color=style.DECK_BLUE, ms=7, lw=2, zorder=3,
                label=f"Pooled: one shared $\\mu$  ({per_doubling(lz_p):+.1f} per doubling of $w$)")
    bottom.plot(WIDTHS, lz_u, "o-", color=style.GREY, mfc="white", mew=1.8, ms=7, lw=2, zorder=3,
                label=f"Unpooled: nine $\\mu_c$  ({per_doubling(lz_u):+.1f} per doubling of $w$)")
    for k in (0, len(WIDTHS) - 1):
        w = WIDTHS[k] * (1.09 if k == 0 else 0.92)
        bottom.annotate("", xy=(w, lz_u[k]), xytext=(w, lz_p[k]),
                        arrowprops=dict(arrowstyle="<->", color=style.INK, lw=1.1, shrinkA=0, shrinkB=0))
        bottom.text(w * (1.07 if k == 0 else 0.93), (lz_p[k] + lz_u[k]) / 2,
                    f"ln B = {lz_p[k] - lz_u[k]:+.1f}", ha="left" if k == 0 else "right",
                    va="center", fontsize=10, color=style.INK)
    bottom.set_ylim(min(lz_u) - 17.0, max(lz_p) + 3)   # room below the curves for the legend
    bottom.grid(axis="y", color=style.HAIR, lw=0.7)
    bottom.set_axisbelow(True)
    bottom.set_ylabel(r"Log evidence  $\ln Z$")
    bottom.set_title("Both evidences shrink, at different rates", fontsize=12)
    handles, labels = bottom.get_legend_handles_labels()
    bottom.legend(handles[1:] + handles[:1], labels[1:] + labels[:1], loc="lower left", fontsize=9.5)
    for ax in (top_ax, bottom):
        ax.set_xscale("log")
        style.plain_log_axis(ax.xaxis)
        ax.set_xticks(WIDTHS, [f"{w:g}" for w in WIDTHS])
        ax.set_xlim(0.8, 25)
        ax.set_xlabel(r"Width $w$ of the hyperprior  $\mu \sim N(0, w^2)$")
    fig.tight_layout(w_pad=3.0)
    fig.savefig(OUT / "rv_bayes_factor.pdf")
    plt.close(fig)


# --------------------------------------------------------------------------------------------- metallicity
MET_MODELS = {"gaussian": dict(label="Gaussian", colour=style.DECK_RED),
              "student_t_scatter": dict(label="Student-t + extra scatter", colour=style.DECK_GREEN)}


def dataset_band(band, n, width, k=1.96):
    """Range in which the histogram bar (density) of ONE dataset of n stars falls around the predicted curve:
    Poisson scatter of the expected count per bar, combined with the posterior range of the curve."""
    lam_lo, lam_hi = band * n * width
    lo = np.maximum(lam_lo - k * np.sqrt(lam_lo), 0.0) / (n * width)
    hi = (lam_hi + k * np.sqrt(lam_hi)) / (n * width)
    return np.maximum(lo, 1e-7), hi


def residual_panel(ax, z_obs, ppc):
    """All stars, log scale: observed residuals (bars) and the predicted density of both models (median over
    posterior draws); the band is the 95% range of the bars of a single dataset."""
    edges = np.arange(-15, 15.5, 0.5)
    centres = 0.5 * (edges[1:] + edges[:-1])
    counts, _ = np.histogram(z_obs, edges)
    ax.bar(centres, counts / (z_obs.size * np.diff(edges)), width=0.5, color=style.DECK_LIGHT, edgecolor="white",
           lw=0.4, zorder=2, label="Observed stars")
    bands = {}
    with np.errstate(divide="ignore"):
        for key, m in MET_MODELS.items():
            lo, hi = dataset_band(ppc[f"{key}/band"], len(z_obs), np.diff(edges)[0])
            bands[key] = ax.fill_between(ppc[f"{key}/grid"], lo, hi, color=m["colour"], alpha=0.22, lw=0, zorder=3)
            ax.plot(ppc[f"{key}/grid"], ppc[f"{key}/curve"], color=m["colour"], lw=2.4, zorder=4,
                    label=f"Predicted: {m['label']}, 95% range")
    ax.set_yscale("log")
    ax.set_ylim(1e-4, 20)                              # room above the curves for the legend
    ax.set_xlim(-15, 15)
    ax.text(0.97, 0.97, f"{np.sum(np.abs(z_obs) > 15)} stars\nbeyond ±15", transform=ax.transAxes, ha="right",
            va="top", fontsize=8.5, color=style.SLATE)
    ax.set_xlabel(r"$z_i = (\mathrm{[M/H]}_i - \mathrm{cluster\ median}) \,/\, \sigma_i$")
    ax.set_ylabel("Density (log scale)")
    handles, labels = ax.get_legend_handles_labels()
    for key, band in bands.items():   # draw each model's band behind its line in the legend
        k = labels.index(f"Predicted: {MET_MODELS[key]['label']}, 95% range")
        handles[k] = (band, handles[k])
    ax.legend(handles, labels, loc="upper left", fontsize=9, handlelength=1.6)


def chi2_panel(ax, names, order, ppc, x_lim):
    """Chi-squared per star (quantile residuals) per cluster and overall, observed against replicated data,
    both models on one axis."""
    n = len(names)
    ys = np.r_[n + 0.6, np.arange(n)[::-1]]
    for (key, m), dy in zip(MET_MODELS.items(), (0.2, -0.2)):
        t_obs, t_rep, nstars = ppc[f"{key}/t_obs"], ppc[f"{key}/t_rep"], ppc[f"{key}/nstars"]
        rows = [("All stars", t_obs.sum(1) / nstars.sum(), t_rep.sum(1) / nstars.sum())]
        rows += [(names[j].replace("_", " "), t_obs[:, j] / nstars[j], t_rep[:, j] / nstars[j]) for j in order]
        for (name, obs, rep), yi in zip(rows, ys):
            lo, hi = np.percentile(rep, [2.5, 97.5])
            ax.plot([lo, hi], [yi + dy, yi + dy], color=m["colour"], lw=4.5, alpha=0.35, solid_capstyle="butt", zorder=2)
            ax.plot([np.median(obs)], [yi + dy], "o", ms=7.5 if name != "All stars" else 9, color=style.INK, zorder=3)
    ax.axhline(n - 0.2, color=style.HAIR, lw=0.8)
    ax.axvline(1.0, color=style.SLATE, lw=0.8, ls=(0, (2, 3)), zorder=1)
    ax.set_yticks(ys, [r[0] for r in rows])
    ax.get_yticklabels()[0].set_fontweight("bold")
    ax.tick_params(axis="y", length=0)
    ax.set_xscale("log")
    style.plain_log_axis(ax.xaxis, subs=(1.0,))
    ax.set_xlim(*x_lim)
    ax.set_ylim(-3.4, n + 1.3)                         # room below the rows for the legend
    ax.grid(axis="x", color=style.HAIR, lw=0.7)
    ax.set_axisbelow(True)
    ax.set_xlabel(r"$\chi^2$ per star of the data under the model   $\sum q_i^2 \,/\, n$")
    handles = [Line2D([], [], marker="o", ls="", ms=7, color=style.INK)]
    handles += [Line2D([], [], color=m["colour"], lw=6, alpha=0.35) for m in MET_MODELS.values()]
    ax.legend(handles, ["Real data", "Simulated: Gaussian (95%)", "Simulated: Student-t + scatter (95%)"],
              loc="lower right", fontsize=9)


def metallicity_figure(path="Metallicity Model/results_mh/ppc.npz"):
    ppc = load(path)
    names, order = [str(x) for x in ppc["names"]], ppc["order"]
    ratios = np.concatenate([np.ravel(ppc[f"{k}/{t}"].sum(1) / ppc[f"{k}/nstars"].sum()) for k in MET_MODELS
                             for t in ("t_obs", "t_rep")]
                            + [np.ravel(ppc[f"{k}/t_obs"] / ppc[f"{k}/nstars"]) for k in MET_MODELS])
    fig, (left, right) = plt.subplots(2, 1, figsize=(COLUMN, 8.6), gridspec_kw=dict(height_ratios=[1, 1.1]))
    residual_panel(left, ppc["z_obs"], ppc)
    left.set_title("Residuals of all stars", fontsize=12)
    chi2_panel(right, names, order, ppc, (0.3, np.max(ratios) * 1.6))
    right.set_title(r"Posterior predictive check: $\chi^2$ per star", fontsize=12)
    fig.tight_layout(h_pad=2.0)
    fig.savefig(OUT / "metallicity_ppc.pdf")
    plt.close(fig)


# --------------------------------------------------------------------------------------------- distance
def depths_figure(path="distance_model/results_dist/depths.npz"):
    """One row per cluster (nearest at the top): posterior median and 95% interval of the depth R_c of both pooled
    models, their population medians with 95% band, and the median r50 of Hunt & Reffert (2023)."""
    z = load(path)
    d = pooling_figures.Clusters([str(x) for x in z["names"]], z["nstars"], z["distance"])
    models = [("gauss", "Gaussian", style.DECK_RED), ("t", "Student-t", style.DECK_GREEN)]
    fig, ax = plt.subplots(figsize=(COLUMN, 4.4))
    y = np.arange(d.n)[::-1]
    for k, (key, label, colour) in enumerate(models):
        lo, med, hi = z[f"{key}/R_pct"][:, d.order]
        pop_lo, pop, pop_hi = z[f"{key}/pop_pct"]
        ax.axvspan(pop_lo, pop_hi, color=colour, alpha=0.12, lw=0, zorder=1)
        ax.axvline(pop, color=colour, lw=1.6, ls=(0, (3.5, 3.5)), zorder=2)
        ax.text(pop * 1.06, d.n - 0.35, f"{pop:.1f} pc", color=colour, fontsize=10, ha="left", va="bottom")
        ax.errorbar(med, y + (0.5 - k) * 0.3, xerr=[med - lo, hi - med], fmt="o", ms=6.5, lw=1.8, capsize=0,
                    color=colour, label=f"{label} likelihood", zorder=3)
    lit = np.median(z["r50_hr23"])
    ax.axvline(lit, color=style.GOLD_DARK, lw=1.6, ls=(3.5, (3.5, 3.5)), zorder=2,   # dashes fill the gaps of the others
               label=f"Hunt & Reffert (2023): {lit:.1f} pc")
    ax.set_xscale("log")
    style.plain_log_axis(ax.xaxis)
    ax.set_xlim(1.2, 60)
    ax.set_ylim(-0.6, d.n + 0.25)
    ax.set_yticks(y, [d.names[j].replace("_", " ") for j in d.order], fontsize=10.5)   # nearest at the top
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel(r"Line-of-sight depth  $R_j$  [pc]")
    ax.grid(axis="x", color=style.HAIR, lw=0.7)
    ax.set_axisbelow(True)
    handles, labels = ax.get_legend_handles_labels()
    bands = tuple(Patch(color=colour, alpha=0.25, lw=0) for _, _, colour in models)
    ax.legend(handles[1:] + handles[:1] + [bands], labels[1:] + labels[:1] + ["Population median, 95% band"],
              loc="lower center", bbox_to_anchor=(0.5, 0.99), ncol=2, fontsize=10,
              handler_map={tuple: HandlerTuple(ndivide=None, pad=0.2)})
    fig.tight_layout()
    fig.savefig(OUT / "distance_depths.pdf")
    plt.close(fig)


# --------------------------------------------------------------------------------------------- pooling
def pooling_at_a_glance_figure(d, pools):
    """Report version of Presentation/pooling_at_a_glance.png, for the full page width: cluster names without
    distances (nearest at the top), larger text and panels closer together."""
    panels = [
        ("distance", "Line-of-sight depth  $R_j$  [pc]", True, (3, 60)),
        ("rv", r"Velocity dispersion  $\sigma_v$  [km/s]", True, (1, 9)),
        ("metallicity", "Mean metallicity  [M/H]  [dex]", False, None),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(PAGE, 3.9), sharey=True)
    for ax, (key, xlabel, log, xlim) in zip(axes, panels):
        pooling_figures.forest(ax, pools[key], d, log)
        ax.set_title(style.MODEL_NAMES[key], fontsize=15)
        ax.set_xlabel(xlabel, fontsize=13)
        ax.tick_params(axis="x", labelsize=12)
        if xlim:
            ax.set_xlim(*xlim)
    axes[0].set_yticks(np.arange(d.n)[::-1], [d.names[j].replace("_", " ") for j in d.order], fontsize=12.5)
    handles = [
        Line2D([], [], marker="o", ls="-", color=style.GREY, mfc="white", mew=1.5, ms=7, lw=1.6),
        Line2D([], [], marker="o", ls="-", color=style.BLUE, ms=7, lw=1.8),
        Line2D([], [], color=style.GOLD_DARK, ls="--", lw=1.8),
        Patch(color=style.GOLD, alpha=0.25),
    ]
    fig.legend(handles, ["Unpooled (each cluster alone)", "Pooled (hierarchical)", "Population median",
                         "Population 68% range"], loc="lower center", ncol=4, fontsize=12.5,
               bbox_to_anchor=(0.5, -0.01), columnspacing=2.0)
    fig.tight_layout(rect=(0, 0.08, 1, 1), w_pad=1.0)
    fig.savefig(OUT / "pooling_at_a_glance.pdf")
    plt.close(fig)


# --------------------------------------------------------------------------------------------- main
def main():
    style.apply()
    OUT.mkdir(exist_ok=True)
    rv_figure()
    metallicity_figure()
    depths_figure()
    d, pools = pooling_figures.load()
    pooling_at_a_glance_figure(d, pools)
    pooling_figures.pooling_comparison(d, pools, (COLUMN, 4.6), OUT / "pooling.pdf", compact=True)
    print(f"Figures written to {OUT}")


if __name__ == "__main__":
    main()
