"""Bayes factor of the Radial Velocity Model: pooled vs unpooled, with evidences from nested sampling (dynesty).

For the stars i of cluster c:
    v_i     ~ N(vp_c, s_i^2 + sigma_c^2)
    vp_c    ~ U(-50, 50)
    sigma_c ~ LogNormal(mu, tau),    mu ~ N(0, w),  tau ~ U(0.0001, 2)

    pooled (H):   one (mu, tau) shared by all nine clusters
    unpooled (I): every cluster has its own (mu_c, tau_c) with the same priors. Each sigma_c then has exactly the same
                  prior as in H before anything is learned; the only difference is that nothing is shared.

Two Bayes factors, for several widths w of the mu prior, each width with its own nested-sampling runs
(w = 5 is the NumPyro model, w = 3 the dynesty run in model_comparasion.ipynb):
    left:  ln Z_H(w) - ln Z_I(w)      pooled vs unpooled, both with the same hyperprior width w
    right: ln Z_H(w) - ln Z_H(5)      pooled with width w vs pooled with the model's width 5
A second figure (bayes_factor_rv_evidence.png) shows the left panel next to the log evidences ln Z_H(w) and ln Z_I(w)
themselves: both shrink with w, the unpooled one about nine times faster, and their gap is ln B.

    python Presentation/Results_Checks/RV_model/bayes_factor.py           # uses cached evidences if present
    python Presentation/Results_Checks/RV_model/bayes_factor.py --rerun   # sample again (12 runs in parallel, ~10 minutes)
"""

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import dynesty
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import ndtri

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # shared modules in Results_Checks/
import style  # noqa: E402
from models import HERE, load_data  # noqa: E402

OUT = Path(__file__).resolve().parent / "figures"
CACHE = HERE / ".cache" / "bayes_factor_rv.json"
NLIVE = 1500
WIDTHS = [1.0, 2.0, 3.0, 5.0, 10.0, 20.0]


# --------------------------------------------------------------------------------------------- model
def prior_transform(n, w):
    """Unit cube -> (mu, tau, vp_1..n, sigma_1..n) for n clusters sharing one (mu, tau)."""
    def transform(u):
        mu = w * ndtri(u[0])                                # mu ~ N(0, w)
        tau = 0.0001 + (2.0 - 0.0001) * u[1]                # tau ~ U(0.0001, 2)
        vp = -50.0 + 100.0 * u[2:2 + n]                     # vp ~ U(-50, 50)
        sigma = np.exp(mu + tau * ndtri(u[2 + n:]))         # sigma ~ LogNormal(mu, tau)
        return np.concatenate([[mu, tau], vp, sigma])
    return transform


def log_likelihood(v, e, idx, n):
    def loglike(theta):
        vp, sigma = theta[2:2 + n], theta[2 + n:]
        var = e**2 + sigma[idx] ** 2
        return -0.5 * np.sum((v - vp[idx]) ** 2 / var + np.log(2 * np.pi * var))
    return loglike


def log_evidence(v, e, idx, w, seed):
    n = idx.max() + 1
    sampler = dynesty.NestedSampler(log_likelihood(v, e, idx, n), prior_transform(n, w), ndim=2 + 2 * n,
                                    nlive=NLIVE, bound="multi", sample="rslice", rstate=np.random.default_rng(seed))
    sampler.run_nested(dlogz=0.1, print_progress=False)
    return sampler.results.logz[-1], sampler.results.logzerr[-1]


def run(job):
    """pooled: one run with all clusters. unpooled: nothing is shared, so ln Z is the sum of nine single-cluster runs."""
    model, w, seed = job
    d = load_data()
    if model == "pooled":
        runs = [log_evidence(d.rv, d.rv_err, d.idx, w, seed)]
    else:
        runs = [log_evidence(d.rv[d.idx == c], d.rv_err[d.idx == c], np.zeros((d.idx == c).sum(), int), w, seed + c)
                for c in range(len(d.names))]
    return float(sum(z for z, _ in runs)), float(np.sqrt(sum(s**2 for _, s in runs)))


def run_all():
    jobs = {f"{model} w={w:g}": (model, w, 100 * k + (0 if model == "pooled" else 50))
            for k, w in enumerate(WIDTHS) for model in ("pooled", "unpooled")}
    z = {}
    with ProcessPoolExecutor(max_workers=len(jobs)) as pool:
        futures = {pool.submit(run, job): key for key, job in jobs.items()}
        for f in as_completed(futures):
            z[futures[f]] = f.result()
            print(f"  ln Z  {futures[f]:<16s} = {z[futures[f]][0]:9.2f} +/- {z[futures[f]][1]:.2f}", flush=True)
    return z


# --------------------------------------------------------------------------------------------- figure
BANDS = [(0, 1, "weak"), (1, 3, "positive"), (3, 5, "strong"), (5, 100, "very strong")]
SHADES = ["#FFFFFF", "#F1F4F8", "#E3E9F1", "#D3DCE8"]


def kass_raftery(ax, top, labels=True):
    """Grey evidence bands of Kass & Raftery (1995) on the ln B scale, labelled on the right of the axes."""
    for (lo, hi, name), c in zip(BANDS, SHADES):
        ax.axhspan(lo, hi, color=c, lw=0, zorder=0)
        ax.axhspan(-hi, -lo, color=c, lw=0, zorder=0)
        if labels:
            ax.text(1.02, (lo + min(hi, top)) / 2, name, transform=ax.get_yaxis_transform(), va="center",
                    fontsize=9, color=style.SLATE)
    if labels:
        ax.text(1.02, 1.0, "Kass–Raftery\nscale", transform=ax.transAxes, va="top", fontsize=8, style="italic",
                color=style.GREY)


def panel(ax, lnb, title, ylabel, reference=None, err=None):
    """err (optional): 1-sigma numerical uncertainty of ln B per width, drawn as error bars."""
    ax.axhline(0, color=style.INK, lw=0.9)
    ax.plot(WIDTHS, lnb, "o-", color=style.MODEL_COLOURS["rv"], ms=7, lw=2, zorder=3)
    if err is not None:
        ax.errorbar(WIDTHS, lnb, yerr=err, fmt="none", ecolor=style.INK, elinewidth=1.2, capsize=4, zorder=4)
    if reference is not None:
        ax.plot([reference], [0.0], marker="D", ms=11, mfc="white", mec=style.GOLD_DARK, mew=2.2, zorder=4)
    for w, b in zip(WIDTHS, lnb):
        ax.annotate("reference\n(model)" if w == reference else f"{b:+.1f}", (w, b), xytext=(0, 10),
                    textcoords="offset points", ha="center", fontsize=10, color=style.INK)
    ax.set_xscale("log")
    style.plain_log_axis(ax.xaxis)
    ax.set_xticks(WIDTHS, [f"{w:g}" for w in WIDTHS])
    ax.set_xlim(0.8, 25)
    ax.set_xlabel(r"Width $w$ of the hyperprior  $\mu \sim N(0, w)$")
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=12)


def figure(lnb, lnb_h):
    fig, (left, right) = plt.subplots(1, 2, figsize=(11.5, 5.2), sharey=True)
    top = max(lnb) + 3
    kass_raftery(left, top, labels=False)
    kass_raftery(right, top)
    panel(left, lnb, "Pooled vs unpooled (same $w$)",
          r"$\ln B = \ln Z_{\mathrm{pooled}} - \ln Z_{\mathrm{unpooled}}$")
    panel(right, lnb_h, "Pooled with $w$ vs pooled with $w = 5$",
          r"$\ln B = \ln Z_{\mathrm{pooled}}(w) - \ln Z_{\mathrm{pooled}}(5)$", reference=5.0)
    right.yaxis.set_tick_params(labelleft=True)
    left.set_ylim(min(-3.0, min(lnb_h) - 2), top)
    fig.tight_layout(w_pad=2.5)
    fig.savefig(OUT / "bayes_factor_rv.png")
    plt.close(fig)


def figure_evidence(lnb, lz_p, lz_u, figsize=(11.5, 5.2), path=None, vertical=False, legend_room=7.0,
                    err=None, err_p=None, err_u=None):
    """err, err_p, err_u (optional): 1-sigma numerical uncertainties of ln B and of the two ln Z (error bars)."""
    """Left: ln B pooled vs unpooled. Right: the two log evidences; the gold gap between them is ln B.
    vertical=True stacks the two panels (for a single journal column)."""
    fig, (left, right) = plt.subplots(2, 1, figsize=figsize) if vertical else plt.subplots(1, 2, figsize=figsize)
    top = max(lnb) + 3
    kass_raftery(left, top)
    panel(left, lnb, "Pooled vs unpooled (same $w$)",
          r"$\ln B = \ln Z_{\mathrm{pooled}} - \ln Z_{\mathrm{unpooled}}$", err=err)
    left.set_ylim(-3.0, top)
    for lz, e in ((lz_p, err_p), (lz_u, err_u)):
        if e is not None:
            right.errorbar(WIDTHS, lz, yerr=e, fmt="none", ecolor=style.INK, elinewidth=1.2, capsize=4, zorder=4)

    k5, k20 = WIDTHS.index(5.0), WIDTHS.index(20.0)
    per_doubling = lambda lz: (lz[k20] - lz[k5]) / np.log2(20 / 5)      # noqa: E731
    right.fill_between(WIDTHS, lz_u, lz_p, color=style.GOLD, alpha=0.35, lw=0, zorder=1,
                       label=r"gap $= \ln B$")
    right.plot(WIDTHS, lz_p, "o-", color=style.DECK_BLUE, ms=7, lw=2, zorder=3,
               label=f"Pooled: one shared $\\mu$  ({per_doubling(lz_p):+.1f} per doubling of $w$)")
    right.plot(WIDTHS, lz_u, "o-", color=style.GREY, mfc="white", mew=1.8, ms=7, lw=2, zorder=3,
               label=f"Unpooled: nine $\\mu_c$  ({per_doubling(lz_u):+.1f} per doubling of $w$)")
    for k in (0, len(WIDTHS) - 1):
        w = WIDTHS[k] * (1.09 if k == 0 else 0.92)
        right.annotate("", xy=(w, lz_u[k]), xytext=(w, lz_p[k]),
                       arrowprops=dict(arrowstyle="<->", color=style.INK, lw=1.1, shrinkA=0, shrinkB=0))
        gap = f"ln B = {lz_p[k] - lz_u[k]:+.1f}" + ("" if err is None else f" ± {err[k]:.1f}")
        right.text(w * (1.07 if k == 0 else 0.93), (lz_p[k] + lz_u[k]) / 2, gap,
                   ha="left" if k == 0 else "right", va="center", fontsize=10, color=style.INK)
    right.set_xscale("log")
    style.plain_log_axis(right.xaxis)
    right.set_xticks(WIDTHS, [f"{w:g}" for w in WIDTHS])
    right.set_xlim(0.8, 25)
    right.set_ylim(min(lz_u) - legend_room, max(lz_p) + 3)
    right.grid(axis="y", color=style.HAIR, lw=0.7)
    right.set_axisbelow(True)
    right.set_xlabel(r"Width $w$ of the hyperprior  $\mu \sim N(0, w)$")
    right.set_ylabel(r"Log evidence  $\ln Z$")
    right.set_title("Both evidences shrink, at different rates", fontsize=12)
    handles, labels = right.get_legend_handles_labels()
    right.legend(handles[1:] + handles[:1], labels[1:] + labels[:1], loc="lower left", fontsize=9.5)
    fig.tight_layout(w_pad=3.0)
    fig.savefig(path or OUT / "bayes_factor_rv_evidence.png")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rerun", action="store_true", help="run the nested sampling again instead of using the cache")
    args = parser.parse_args()

    style.apply()
    OUT.mkdir(exist_ok=True)
    if CACHE.exists() and not args.rerun:
        z = json.loads(CACHE.read_text())
    else:
        print(f"Nested sampling ({2 * len(WIDTHS)} runs in parallel):")
        z = run_all()
        CACHE.parent.mkdir(exist_ok=True)
        CACHE.write_text(json.dumps(z, indent=2))

    lnb = np.array([z[f"pooled w={w:g}"][0] - z[f"unpooled w={w:g}"][0] for w in WIDTHS])
    err = np.array([np.hypot(z[f"pooled w={w:g}"][1], z[f"unpooled w={w:g}"][1]) for w in WIDTHS])
    print("\n  w     ln Z pooled   ln Z unpooled   ln B")
    for w, b, s in zip(WIDTHS, lnb, err):
        print(f"  {w:<4g} {z[f'pooled w={w:g}'][0]:12.2f} {z[f'unpooled w={w:g}'][0]:15.2f}   {b:+6.2f} +/- {s:.2f}")
    ref = z["pooled w=5"]
    lnb_h = np.array([z[f"pooled w={w:g}"][0] - ref[0] for w in WIDTHS])
    err_h = np.array([0.0 if w == 5 else np.hypot(z[f"pooled w={w:g}"][1], ref[1]) for w in WIDTHS])
    print("\n  w     ln Z pooled(w) - ln Z pooled(5)")
    for w, b, s in zip(WIDTHS, lnb_h, err_h):
        print(f"  {w:<4g} {b:+6.2f} +/- {s:.2f}")
    figure(lnb, lnb_h)
    lz_p = np.array([z[f"pooled w={w:g}"][0] for w in WIDTHS])
    lz_u = np.array([z[f"unpooled w={w:g}"][0] for w in WIDTHS])
    figure_evidence(lnb, lz_p, lz_u)
    print(f"\nFigures written to {OUT / 'bayes_factor_rv.png'} and {OUT / 'bayes_factor_rv_evidence.png'}")


if __name__ == "__main__":
    main()
