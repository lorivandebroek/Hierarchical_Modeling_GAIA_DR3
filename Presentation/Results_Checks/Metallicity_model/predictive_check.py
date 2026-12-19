"""Posterior predictive checks of the Metallicity Model for four likelihoods.

Models (Metallicity Model/metallicity_model.ipynb), for the stars i of cluster j:
    gaussian:           mh_i ~ N(theta_j, sigma_i^2)                           (the notebook)
    gaussian_scatter:   mh_i ~ N(theta_j, sigma_i^2 + s^2)
    student_t:          mh_i ~ StudentT(nu, theta_j, sigma_i)
    student_t_scatter:  mh_i ~ StudentT(nu, theta_j, sqrt(sigma_i^2 + s^2))
    all:                theta_j ~ N(mu, tau), mu ~ U(-2, 2), tau ~ U(0, 0.5), nu ~ Gamma(2, 0.1), s ~ HalfNormal(0.5) dex;
                        sigma_i = (upper - lower) / 2 of the Gaia GSP-Spec interval

Two checks:
  1. Residual distribution, from the data alone and therefore identical for every model:
         z_i = (mh_i - median of the cluster's mh) / sigma_i,
     compared with the same statistic of replicated data (one curve per model).
  2. Chi-squared posterior predictive check on quantile residuals q_i = Phi^-1( F(mh_i | theta, nu, s) ): each star
     is passed through the cumulative distribution of its own model and mapped back to a standard normal. If the
     model is right, q_i ~ N(0, 1) for any likelihood, so sum q_i^2 / n is about 1. For the Gaussian model q_i is
     exactly (mh_i - theta_j) / sigma_i, i.e. the chi-squared of the notebook.

    python Presentation/Results_Checks/Metallicity_model/predictive_check.py           # cached fits if present
    python Presentation/Results_Checks/Metallicity_model/predictive_check.py --refit   # sample the new models again
"""

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.stats import norm
from scipy.stats import t as student_t

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # shared modules in Results_Checks/
import jax.numpy as jnp  # noqa: E402
import numpyro  # noqa: E402
import numpyro.distributions as dist  # noqa: E402

import style  # noqa: E402
from models import HERE, _run, fit_all, load_data  # noqa: E402

OUT = Path(__file__).resolve().parent / "figures"
N_DRAWS = 2000
CURVE_DRAWS = 300   # posterior draws for the predicted density curves
TAIL = 5.0


# --------------------------------------------------------------------------------------------- models
def met_model(mh, mh_err, ci, n, heavy_tails=False, scatter=False):
    mu_pop = numpyro.sample("mu_pop", dist.Uniform(-2.0, 2.0))
    tau_pop = numpyro.sample("tau_pop", dist.Uniform(0.0, 0.5))
    theta = numpyro.sample("theta", dist.Normal(mu_pop, tau_pop).expand([n]))
    s = numpyro.sample("s", dist.HalfNormal(0.5)) if scatter else 0.0
    scale = jnp.sqrt(mh_err**2 + s**2)
    if heavy_tails:
        nu = numpyro.sample("nu", dist.Gamma(2.0, 0.1))
        numpyro.sample("mh_obs", dist.StudentT(nu, theta[ci], scale), obs=mh)
    else:
        numpyro.sample("mh_obs", dist.Normal(theta[ci], scale), obs=mh)


MODELS = {
    "gaussian": dict(label="Gaussian", colour=style.DECK_RED),
    "gaussian_scatter": dict(label="Gaussian + extra scatter", colour=style.DECK_BLUE, heavy_tails=False,
                             scatter=True, seed=13),
    "student_t": dict(label="Student-t", colour=style.GOLD_DARK, heavy_tails=True, scatter=False, seed=11),
    "student_t_scatter": dict(label="Student-t + extra scatter", colour=style.DECK_GREEN, heavy_tails=True,
                              scatter=True, seed=12),
}


def fits(d, refit=False):
    out = {"gaussian": fit_all(d)["met_pooled"]}
    for key, m in MODELS.items():
        if key == "gaussian":
            continue
        cache = HERE / ".cache" / f"metallicity_{key}.npz"
        if cache.exists() and not refit:
            out[key] = dict(np.load(cache))
            continue
        out[key] = _run(f"metallicity {key}", met_model, m["seed"], jnp.asarray(d.mh), jnp.asarray(d.mh_err),
                        jnp.asarray(d.idx), d.n, heavy_tails=m["heavy_tails"], scatter=m["scatter"])
        cache.parent.mkdir(exist_ok=True)
        np.savez_compressed(cache, **out[key])
    return out


# --------------------------------------------------------------------------------------------- checks
def standardized(y, d):
    """z = (y - cluster median of y) / sigma, for data (stars) or replicated data (draws x stars)."""
    y = np.atleast_2d(y)
    centre = np.empty_like(y)
    for j in range(d.n):
        m = d.idx == j
        centre[:, m] = np.median(y[:, m], axis=1, keepdims=True)
    return (y - centre) / d.mh_err


def quantile_residuals(y, centre, scale, nu):
    """Phi^-1 of the model CDF at y (both tails computed separately for accuracy)."""
    x = (y - centre) / scale
    if nu is None:
        return x
    lower = norm.ppf(student_t.cdf(np.minimum(x, 0.0), nu))
    upper = -norm.ppf(student_t.sf(np.maximum(x, 0.0), nu))
    return np.where(x < 0, lower, upper)


def robust_width(z):
    return 1.4826 * np.median(np.abs(z - np.median(z, axis=-1, keepdims=True)), axis=-1)


def predicted_density(d, fit, draws, grid):
    """Predicted density of z = (mh - cluster centre) / sigma on `grid`, one smooth curve per posterior draw
    (draws x grid): every star's model distribution around its cluster mean theta_j, written in z and averaged
    over all stars. For the Gaussian model this is exactly N(0, 1) for every draw (no free parameter changes it);
    for the other models the curves differ through nu and s, which gives the band."""
    out = np.empty((len(draws), len(grid)))
    for k, i in enumerate(draws):
        scale = np.sqrt(d.mh_err**2 + (fit["s"][i] ** 2 if "s" in fit else 0.0))
        x = grid[:, None] * d.mh_err / scale                                          # grid x stars
        pdf = student_t.pdf(x, fit["nu"][i]) if "nu" in fit else norm.pdf(x)
        out[k] = np.mean(pdf * d.mh_err / scale, axis=1)
    return out


def check(d, fit, z_obs, seed=0):
    rng = np.random.default_rng(seed)
    s = rng.choice(len(fit["theta"]), size=N_DRAWS, replace=False)
    centre = fit["theta"][s][:, d.idx]
    scale = np.sqrt(d.mh_err**2 + (fit["s"][s, None] ** 2 if "s" in fit else 0.0))
    nu = fit["nu"][s, None] if "nu" in fit else None
    noise = rng.standard_normal((N_DRAWS, len(d.mh))) if nu is None else rng.standard_t(nu, (N_DRAWS, len(d.mh)))
    y_rep = centre + scale * noise

    q_obs, q_rep = quantile_residuals(d.mh, centre, scale, nu), quantile_residuals(y_rep, centre, scale, nu)
    t_obs = np.stack([np.sum(q_obs[:, d.idx == j] ** 2, axis=1) for j in range(d.n)], axis=1)
    t_rep = np.stack([np.sum(q_rep[:, d.idx == j] ** 2, axis=1) for j in range(d.n)], axis=1)

    z_rep = standardized(y_rep, d)
    w_obs, w_rep = robust_width(z_obs), robust_width(z_rep)
    f_obs, f_rep = np.mean(np.abs(z_obs) > TAIL), np.mean(np.abs(z_rep) > TAIL, axis=1)
    cover = {q: np.mean((d.mh >= np.percentile(y_rep, 50 - q / 2, axis=0)) &
                        (d.mh <= np.percentile(y_rep, 50 + q / 2, axis=0))) for q in (68, 95)}
    grid = np.linspace(-15, 15, 401)
    curves = predicted_density(d, fit, s[:CURVE_DRAWS], grid)
    return dict(z_rep=z_rep, t_obs=t_obs, t_rep=t_rep, nstars=np.bincount(d.idx), grid=grid,
                curve=np.median(curves, axis=0), band=np.percentile(curves, [2.5, 97.5], axis=0),
                chi2=np.median(t_obs.sum(1)) / len(d.mh), p_cluster=np.mean(t_rep >= t_obs, axis=0),
                p_total=np.mean(t_rep.sum(1) >= t_obs.sum(1)),
                width=(w_obs, np.median(w_rep), np.mean(w_rep >= w_obs)),
                tail=(f_obs, np.median(f_rep), np.mean(f_rep >= f_obs)), cover=cover)


# --------------------------------------------------------------------------------------------- figures
def density(z, edges):
    counts, _ = np.histogram(z, edges)
    return counts / (np.size(z) * np.diff(edges))


def dataset_band(band, n, width, k=1.96):
    """Range in which the histogram bar (density) of ONE dataset of n stars falls, around the predicted curve:
    expected stars per bar lam = density * n * width, Poisson scatter +- k sqrt(lam), combined with the
    posterior range of the curve (`band`, lower and upper). Smooth, because lam is smooth."""
    lam_lo, lam_hi = band * n * width
    lo = np.maximum(lam_lo - k * np.sqrt(lam_lo), 0.0) / (n * width)
    hi = (lam_hi + k * np.sqrt(lam_hi)) / (n * width)
    return np.maximum(lo, 1e-7), hi


def residual_panel(ax, z_obs, checks, show, reference=None, legend=True):
    """All stars, log scale: data bars (identical everywhere) and the predicted density of the models in `show`
    (median over posterior draws); the band is the 95% range of the bars of a single dataset (dataset_band)."""
    edges = np.arange(-15, 15.5, 0.5)
    centres = 0.5 * (edges[1:] + edges[:-1])
    ax.bar(centres, density(z_obs, edges), width=0.5, color=style.DECK_LIGHT, edgecolor="white", lw=0.4, zorder=2,
           label="Observed stars")
    with np.errstate(divide="ignore"):
        if reference:
            ax.plot(checks[reference]["grid"], checks[reference]["curve"], color=MODELS[reference]["colour"], lw=1.3,
                    ls=(0, (3, 2)), alpha=0.8, zorder=3, label=f"{MODELS[reference]['label']} (for reference)")
        bands = {}
        for key in show:
            c = checks[key]
            lo, hi = dataset_band(c["band"], len(z_obs), np.diff(edges)[0])
            bands[key] = ax.fill_between(c["grid"], lo, hi, color=MODELS[key]["colour"], alpha=0.22, lw=0, zorder=3)
            ax.plot(c["grid"], c["curve"], color=MODELS[key]["colour"], lw=2.4, zorder=4,
                    label=f"Predicted: {MODELS[key]['label']}, 95% range")
    ax.set_yscale("log")
    ax.set_ylim(1e-4, 1.0)
    ax.set_xlim(-15, 15)
    ax.text(0.97, 0.97, f"{np.sum(np.abs(z_obs) > 15)} stars\nbeyond ±15", transform=ax.transAxes, ha="right",
            va="top", fontsize=8.5, color=style.SLATE)
    ax.set_xlabel(r"$z_i = (\mathrm{[M/H]}_i - \mathrm{cluster\ median}) \,/\, \sigma_i$")
    ax.set_ylabel("Density (log scale)")
    if legend:
        handles, labels = ax.get_legend_handles_labels()
        for key, band in bands.items():   # draw each model's band behind its line in the legend
            k = labels.index(f"Predicted: {MODELS[key]['label']}, 95% range")
            handles[k] = (band, handles[k])
        ax.legend(handles, labels, loc="upper left", fontsize=9, handlelength=1.6)


def chi2_panel(ax, d, c, colour, x_lim, dy=0.0, band_lw=7, legend=True):
    """Chi-squared per star (quantile residuals) per cluster and overall: observed against replicated data.
    dy shifts the rows vertically and band_lw sets the band width, so that two models can share one axis."""
    rows = [("All stars", c["t_obs"].sum(1) / len(d.mh), c["t_rep"].sum(1) / len(d.mh))]
    rows += [(d.names[j].replace("_", " "), c["t_obs"][:, j] / c["nstars"][j], c["t_rep"][:, j] / c["nstars"][j])
             for j in d.order]
    ys = np.r_[d.n + 0.6, np.arange(d.n)[::-1]]
    for (name, obs, rep), yi in zip(rows, ys):
        lo, hi = np.percentile(rep, [2.5, 97.5])
        ax.plot([lo, hi], [yi + dy, yi + dy], color=colour, lw=band_lw, alpha=0.35, solid_capstyle="butt", zorder=2)
        ax.plot([np.median(obs)], [yi + dy], "o", ms=7.5 if name != "All stars" else 9, color=style.INK, zorder=3)
    ax.axhline(d.n - 0.2, color=style.HAIR, lw=0.8)
    ax.axvline(1.0, color=style.SLATE, lw=0.8, ls=(0, (2, 3)), zorder=1)
    ax.set_yticks(ys, [r[0] for r in rows])
    ax.get_yticklabels()[0].set_fontweight("bold")
    ax.tick_params(axis="y", length=0)
    ax.set_xscale("log")
    style.plain_log_axis(ax.xaxis, subs=(1.0,))
    ax.set_xlim(*x_lim)
    ax.set_ylim(-1.9, d.n + 1.3)                     # empty band at the bottom for the legend
    ax.grid(axis="x", color=style.HAIR, lw=0.7)
    ax.set_axisbelow(True)
    ax.set_xlabel(r"$\chi^2$ per star of the data under the model   $\sum q_i^2 \,/\, n$")
    if legend:
        handles = [Line2D([], [], marker="o", ls="", ms=7.5, color=style.INK), Line2D([], [], color=colour, lw=7, alpha=0.35)]
        ax.legend(handles, ["Real data", "Simulated from the model (95% range)"], loc="lower right", fontsize=9)


def slide_figure(d, z_obs, checks, key, path, x_lim, reference=None, figsize=(11.5, 5.2)):
    fig, (left, right) = plt.subplots(1, 2, figsize=figsize, gridspec_kw=dict(width_ratios=[1.15, 1]))
    residual_panel(left, z_obs, checks, [key], reference)
    left.set_title("Residuals of all stars", fontsize=12)
    chi2_panel(right, d, checks[key], MODELS[key]["colour"], x_lim)
    right.set_title(r"Posterior predictive check: $\chi^2$ per star", fontsize=12)
    fig.tight_layout(w_pad=3.0)
    fig.savefig(path)
    plt.close(fig)


def slide_figures(d, z_obs, checks, out, figsize=(11.5, 5.2)):
    """The two slide figures (Gaussian, Student-t + scatter) with a common chi^2 axis."""
    ratios = np.concatenate([np.ravel(c[k].sum(1) / len(d.mh)) for key, c in checks.items()
                             if key in ("gaussian", "student_t_scatter") for k in ("t_obs", "t_rep")]
                            + [np.ravel(checks[k]["t_obs"] / checks[k]["nstars"]) for k in ("gaussian", "student_t_scatter")])
    x_lim = (0.3, np.max(ratios) * 1.6)
    slide_figure(d, z_obs, checks, "gaussian", out / "slide_1_gaussian.png", x_lim, figsize=figsize)
    slide_figure(d, z_obs, checks, "student_t_scatter", out / "slide_2_student_t_scatter.png", x_lim,
                 reference="gaussian", figsize=figsize)


def backup_tiles(d, z_obs, checks, show, path):
    """One zoomed-in panel per cluster (nearest first): data bars and the replicated residuals of `show`."""
    fig, axes = plt.subplots(3, 3, figsize=(11.5, 6.2), sharex=True, sharey=True)
    edges = np.arange(-8, 8.5, 0.5)
    centres = 0.5 * (edges[1:] + edges[:-1])
    for ax, j in zip(axes.ravel(), d.order):
        m = d.idx == j
        ax.bar(centres, density(z_obs[m], edges), width=0.5, color=style.DECK_LIGHT, edgecolor="white", lw=0.4)
        for key in show:
            ax.plot(centres, density(checks[key]["z_rep"][:, m], edges), color=MODELS[key]["colour"], lw=2.2)
        ax.set_title(d.label(j), fontsize=10.5, pad=3)
        out = np.sum(np.abs(z_obs[m]) > 8)
        if out:
            ax.text(0.98, 0.95, f"+{out} beyond ±8", transform=ax.transAxes, ha="right", va="top", fontsize=8,
                    color=style.SLATE)
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
    axes[0, 0].set_xlim(-8, 8)
    axes[0, 0].set_xticks([-5, 0, 5])
    axes[0, 0].set_ylim(0, 0.62)
    for ax in axes[-1]:
        ax.set_xlabel(r"$z_i$  (zoomed in)")
    handles = [Patch(color=style.DECK_LIGHT, label="Observed stars")]
    handles += [Line2D([], [], color=MODELS[k]["colour"], lw=2.2, label=f"Predicted: {MODELS[k]['label']}") for k in show]
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), fontsize=10, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.06, 1, 1), h_pad=1.2)
    fig.savefig(path)
    plt.close(fig)


def backup_models(d, z_obs, checks, fitted, keys, path):
    """One residual panel per model, each against the Gaussian for reference, with the fitted nu / s and chi^2."""
    fig, axes = plt.subplots(1, len(keys), figsize=(11.5, 4.6), sharey=True)
    for ax, key in zip(axes, keys):
        residual_panel(ax, z_obs, checks, [key], reference="gaussian", legend=False)
        f, c = fitted[key], checks[key]
        params = []
        if "nu" in f:
            params.append(rf"$\nu$ = {np.median(f['nu']):.1f}")
        if "s" in f:
            params.append(f"s = {np.median(f['s']):.2f} dex")
        params.append(rf"$\chi^2$/n = {c['chi2']:.2f}")
        ax.text(0.03, 0.97, "\n".join(params), transform=ax.transAxes, va="top", fontsize=9.5, color=style.INK)
        ax.set_title(MODELS[key]["label"], fontsize=12, color=MODELS[key]["colour"])
        if ax is not axes[0]:
            ax.set_ylabel("")
    handles = [Patch(color=style.DECK_LIGHT, label="Observed stars"),
               Line2D([], [], color=MODELS["gaussian"]["colour"], lw=1.3, ls=(0, (3, 2)), label="Gaussian (reference)"),
               Patch(color=style.GREY, alpha=0.3, label="Shaded: 95% range of one simulated dataset")]
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=10, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.07, 1, 1), w_pad=1.5)
    fig.savefig(path)
    plt.close(fig)


# --------------------------------------------------------------------------------------------- main
def report(d, z_obs, fitted, checks):
    for key, f in fitted.items():
        bits = [f"{p} = {np.median(f[p]):.3f} [{np.percentile(f[p], 5):.3f}, {np.percentile(f[p], 95):.3f}]"
                for p in ("nu", "s") if p in f]
        if bits:
            print(f"{MODELS[key]['label']:<27s} " + ",  ".join(bits))
    print(f"\nData: robust width of z {robust_width(z_obs):.2f}, share |z| > {TAIL:g}: {np.mean(np.abs(z_obs) > TAIL):.1%}")
    print(f"\n{'model':<27s} {'chi2/n':>7s} {'P all':>6s} {'clusters P<.05':>15s} {'width rep':>10s} {'P':>6s}"
          f" {'tail rep':>9s} {'P':>6s} {'68%':>5s} {'95%':>5s}")
    for key, c in checks.items():
        print(f"{MODELS[key]['label']:<27s} {c['chi2']:7.2f} {c['p_total']:6.3f} {np.sum(c['p_cluster'] < 0.05):15d}"
              f" {c['width'][1]:10.2f} {c['width'][2]:6.3f} {c['tail'][1]:9.1%} {c['tail'][2]:6.3f}"
              f" {c['cover'][68]:5.0%} {c['cover'][95]:5.0%}")
    for key in ("gaussian", "student_t_scatter"):
        print(f"  per-cluster P ({MODELS[key]['label']}): " + " ".join(f"{p:.2f}" for p in checks[key]["p_cluster"][d.order]))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--refit", action="store_true", help="sample the extended models again")
    args = parser.parse_args()

    style.apply()
    OUT.mkdir(exist_ok=True)
    d = load_data()
    fitted = fits(d, args.refit)
    z_obs = standardized(d.mh, d)[0]
    checks = {key: check(d, f, z_obs) for key, f in fitted.items()}
    report(d, z_obs, fitted, checks)
    slide_figures(d, z_obs, checks, OUT)
    backup_tiles(d, z_obs, checks, ["gaussian", "student_t_scatter"], OUT / "backup_clusters.png")
    backup_models(d, z_obs, checks, fitted, ["gaussian_scatter", "student_t", "student_t_scatter"],
                  OUT / "backup_models.png")
    print(f"\nFigures written to {OUT}")


if __name__ == "__main__":
    main()
