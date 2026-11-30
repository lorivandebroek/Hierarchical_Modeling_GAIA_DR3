"""Bayes factor of the Radial Velocity Model: pooled vs unpooled, with evidences from nested sampling (dynesty).

For the stars i of cluster c:
    v_i     ~ N(vp_c, s_i^2 + sigma_c^2)
    vp_c    ~ U(-50, 50)
    sigma_c ~ LogNormal(mu, tau),    mu ~ N(0, w),  tau ~ U(0.0001, 2)

    pooled (H):   one (mu, tau) shared by all nine clusters
    unpooled (I): every cluster has its own (mu_c, tau_c) with the same priors. Each sigma_c then has exactly the same
                  prior as in H before anything is learned; the only difference is that nothing is shared.

ln B = ln Z_H - ln Z_I is computed for several widths w of the mu prior, each with its own nested-sampling runs
(w = 5 is the NumPyro model, w = 3 the dynesty run in model_comparasion.ipynb).

    python Presentation/Results_Checks/bayes_factor.py           # uses cached evidences if present
    python Presentation/Results_Checks/bayes_factor.py --rerun   # sample again (12 runs in parallel, ~10 minutes)
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor, as_completed

import dynesty
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import ndtri

import style
from models import HERE, load_data

OUT = HERE / "figures"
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


def figure(lnb, err):
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    top = max(lnb + err) + 3
    for (lo, hi, name), c in zip(BANDS, SHADES):
        ax.axhspan(lo, hi, color=c, lw=0, zorder=0)
        ax.axhspan(-hi, -lo, color=c, lw=0, zorder=0)
        ax.text(1.01, (lo + min(hi, top)) / 2, name, transform=ax.get_yaxis_transform(), va="center", fontsize=9,
                color=style.SLATE)
    ax.axhline(0, color=style.INK, lw=0.9)
    ax.errorbar(WIDTHS, lnb, yerr=err, fmt="o-", color=style.MODEL_COLOURS["rv"], ms=7, lw=2, capsize=4, zorder=3)
    for w, b in zip(WIDTHS, lnb):
        ax.annotate(f"{b:+.1f}", (w, b), xytext=(0, 10), textcoords="offset points", ha="center", fontsize=10,
                    color=style.INK)
    ax.set_xscale("log")
    style.plain_log_axis(ax.xaxis)
    ax.set_xticks(WIDTHS, [f"{w:g}" for w in WIDTHS])
    ax.set_xlim(0.8, 25)
    ax.set_ylim(min(-2.0, min(lnb - err) - 2), top)
    ax.set_xlabel(r"Width $w$ of the hyperprior  $\mu \sim N(0, w)$   (same in both models)")
    ax.set_ylabel(r"$\ln B = \ln Z_{\mathrm{pooled}} - \ln Z_{\mathrm{unpooled}}$")
    fig.tight_layout()
    fig.savefig(OUT / "bayes_factor_rv.png")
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
    figure(lnb, err)
    print(f"\nFigure written to {OUT / 'bayes_factor_rv.png'}")


if __name__ == "__main__":
    main()
