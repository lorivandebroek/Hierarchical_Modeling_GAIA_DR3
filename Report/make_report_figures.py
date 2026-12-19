"""Figures and numbers of the written report (BSTAT group report).

Reuses the analysis code of Presentation/Results_Checks (same models, cached posteriors and evidences) and redraws
the four report figures as vector PDFs. Figures are drawn at about 1.5x their printed width and scaled down in LaTeX,
so 11 pt plot text prints at about 7.5 pt. The script also prints every number quoted in the report, including the
posterior summaries and sampling diagnostics of Table I.

    python Report/make_report_figures.py            # uses the caches in Presentation/Results_Checks/.cache
    python Report/make_report_figures.py --refit    # sample all models again first (about 2 minutes)

The nested-sampling evidences are read from the cache of RV_model/bayes_factor.py (run that script first, ~10 min).
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "Presentation" / "Results_Checks"
for sub in ("", "RV_model", "Metallicity_model", "Distance_model"):
    sys.path.insert(0, str(ROOT / sub))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from numpyro.diagnostics import effective_sample_size, split_gelman_rubin  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

import bayes_factor  # noqa: E402
import gauss_vs_student  # noqa: E402
import pooling_figures  # noqa: E402
import predictive_check as pc  # noqa: E402
import qq_check  # noqa: E402
import style  # noqa: E402
from models import N_CHAINS, fit_all, load_data, pooling  # noqa: E402

OUT = Path(__file__).resolve().parent / "figures"
COLUMN, PAGE = 5.2, 10.6   # drawing widths [in]; printed at 3.4 in (column) and 7.1 in (page)


# --------------------------------------------------------------------------------------------- figures
def rv_figure():
    z = json.loads(bayes_factor.CACHE.read_text())
    lz_p = np.array([z[f"pooled w={w:g}"][0] for w in bayes_factor.WIDTHS])
    lz_u = np.array([z[f"unpooled w={w:g}"][0] for w in bayes_factor.WIDTHS])
    # 1-sigma numerical uncertainties reported by dynesty; the unpooled one combines the nine cluster runs
    e_p = np.array([z[f"pooled w={w:g}"][1] for w in bayes_factor.WIDTHS])
    e_u = np.array([z[f"unpooled w={w:g}"][1] for w in bayes_factor.WIDTHS])
    bayes_factor.figure_evidence(lz_p - lz_u, lz_p, lz_u, (COLUMN, 6.6), OUT / "rv_bayes_factor.pdf", vertical=True,
                                 legend_room=17.0, err=np.hypot(e_p, e_u), err_p=e_p, err_u=e_u)
    return z, lz_p, lz_u


def metallicity_figure(d, checks):
    keys = ("gaussian", "student_t_scatter")
    ratios = np.concatenate([np.ravel(checks[k][t].sum(1) / len(d.mh)) for k in keys for t in ("t_obs", "t_rep")]
                            + [np.ravel(checks[k]["t_obs"] / checks[k]["nstars"]) for k in keys])
    fig, (left, right) = plt.subplots(2, 1, figsize=(COLUMN, 8.6), gridspec_kw=dict(height_ratios=[1, 1.1]))
    z_obs = pc.standardized(d.mh, d)[0]
    pc.residual_panel(left, z_obs, checks, list(keys))
    left.set_ylim(1e-4, 20)                              # room above the curves for the legend
    left.set_title("Residuals of all stars", fontsize=12)
    for key, dy in zip(keys, (0.2, -0.2)):
        pc.chi2_panel(right, d, checks[key], pc.MODELS[key]["colour"], (0.3, np.max(ratios) * 1.6), dy=dy,
                      band_lw=4.5, legend=False)
    handles = [Line2D([], [], marker="o", ls="", ms=7, color=style.INK)]
    handles += [Line2D([], [], color=pc.MODELS[k]["colour"], lw=6, alpha=0.35) for k in keys]
    right.legend(handles, ["Real data", "Simulated: Gaussian (95%)", "Simulated: Student-t + scatter (95%)"],
                 loc="lower right", fontsize=9)
    right.set_ylim(-3.4, d.n + 1.3)                      # room below the rows for the legend
    right.set_title(r"Posterior predictive check: $\chi^2$ per star", fontsize=12)
    fig.tight_layout(h_pad=2.0)
    fig.savefig(OUT / "metallicity_ppc.pdf")
    plt.close(fig)


# --------------------------------------------------------------------------------------------- numbers
def q(x, p=(5, 50, 95)):
    return np.percentile(x, p)


def diagnostics(fit):
    """Max split R-hat and min bulk ESS over all sampled sites, and the number of divergent transitions."""
    if "n_divergent" not in fit:
        raise SystemExit("Cache has no divergence counts: run with --refit once.")
    rhat, ess = [], []
    for site, v in fit.items():
        if site == "n_divergent":
            continue
        chains = np.asarray(v).reshape(N_CHAINS, -1, *np.shape(v)[1:])     # get_samples() is chain-major
        rhat.append(np.max(split_gelman_rubin(chains)))
        ess.append(np.min(effective_sample_size(chains)))
    return max(rhat), min(ess), int(fit["n_divergent"])


def fmt(name, x, scale=lambda v: v, unit=""):
    lo, med, hi = q(scale(x))
    return f"    {name:<26s} {med:8.3f}  [{lo:.3f}, {hi:.3f}] {unit}"


def report_numbers(d, fits, met, checks, z, lz_p, lz_u):
    print("\n=== Table I: posterior medians [90% interval] and diagnostics (max R-hat, min bulk ESS, divergences)")
    rows = [("Radial velocity, pooled", fits["rv_pooled"], [("mu (ln sigma_c)", "mu_pop"), ("tau (ln sigma_c)", "tau_pop")]),
            ("Metallicity, Gaussian", met["gaussian"], [("mu [dex]", "mu_pop"), ("tau [dex]", "tau_pop")]),
            ("Metallicity, Student-t + s", met["student_t_scatter"],
             [("mu [dex]", "mu_pop"), ("tau [dex]", "tau_pop"), ("nu", "nu"), ("s [dex]", "s")]),
            ("Distance, Gaussian", fits["distance_gauss_pooled"], [("mu_R (log10 pc)", "mu")]),
            ("Distance, Student-t", fits["distance_t_pooled"], [("mu_R (log10 pc)", "mu"), ("nu", "nu")])]
    for title, fit, params in rows:
        r, e, n = diagnostics(fit)
        print(f"  {title}:  R-hat {r:.3f}, ESS {e:.0f}, divergences {n}")
        for label, site in params:
            print(fmt(label, fit[site]))
        if "log_tau" in fit:
            print(fmt("tau_R [dex]", fit["log_tau"], lambda v: 10**v))
            print(fmt("10^mu_R [pc]", fit["mu"], lambda v: 10**v))
    for name in ("rv_unpooled", "distance_gauss_unpooled", "distance_t_unpooled"):
        r, e, n = diagnostics(fits[name])
        print(f"  {name}: R-hat {r:.3f}, ESS {e:.0f}, divergences {n}")
    for name in ("gaussian_scatter", "student_t"):
        r, e, n = diagnostics(met[name])
        print(f"  metallicity {name}: R-hat {r:.3f}, ESS {e:.0f}, divergences {n}")

    print("\n=== Radial velocity")
    sig = np.median(fits["rv_pooled"]["sigma_cluster"], axis=0)
    print(f"  sigma_c medians: {sig.min():.2f} to {sig.max():.2f} km/s  "
          + ", ".join(f"{d.names[j]} {sig[j]:.2f}" for j in d.order))
    vp = np.median(fits["rv_pooled"]["vp_cluster"], axis=0)
    print(f"  v_c medians: {vp.min():.1f} to {vp.max():.1f} km/s")
    print("  w      ln Z pooled      ln Z unpooled      ln B   (1-sigma numerical errors from dynesty)")
    for w, a, b in zip(bayes_factor.WIDTHS, lz_p, lz_u):
        ea, eb = z[f"pooled w={w:g}"][1], z[f"unpooled w={w:g}"][1]
        print(f"  {w:<5g} {a:9.2f} ± {ea:.2f} {b:9.2f} ± {eb:.2f} {a - b:+7.2f} ± {np.hypot(ea, eb):.2f}")
    k5, k20 = bayes_factor.WIDTHS.index(5.0), bayes_factor.WIDTHS.index(20.0)
    print(f"  change per doubling of w (5 -> 20): pooled {(lz_p[k20] - lz_p[k5]) / 2:+.2f}, "
          f"unpooled {(lz_u[k20] - lz_u[k5]) / 2:+.2f}; max ln Z error {max(v[1] for v in z.values()):.2f}")

    print("\n=== Metallicity (chi^2 per star on quantile residuals; p = P(T_rep >= T_obs))")
    for key in ("gaussian", "gaussian_scatter", "student_t", "student_t_scatter"):
        c = checks[key]
        lo, hi = np.percentile(c["t_rep"] / c["nstars"], [2.5, 97.5], axis=0)
        obs = np.median(c["t_obs"] / c["nstars"], axis=0)
        out = [f"{d.names[j]} ({'above' if obs[j] > hi[j] else 'below'})" for j in range(d.n)
               if not lo[j] <= obs[j] <= hi[j]]
        print(f"  {key:<18s} chi2/n {c['chi2']:.2f}  p {c['p_total']:.3f}  per cluster {obs.min():.2f}-{obs.max():.2f}  "
              f"outside 95% range ({len(out)}): {', '.join(out)}")
        f = met[key]
        theta = np.median(f["theta"], axis=0)
        extra = "".join(f"  {k} {np.median(f[k]):.3f}" for k in ("nu", "s") if k in f)
        print(f"  {'':<18s} theta medians {theta.min():+.3f} ({d.names[np.argmin(theta)]}) to "
              f"{theta.max():+.3f} ({d.names[np.argmax(theta)]}){extra}")

    shift = np.median(met["student_t_scatter"]["theta"], axis=0) - np.median(met["gaussian"]["theta"], axis=0)
    print("  theta(Student-t + s) - theta(Gaussian): "
          + ", ".join(f"{d.names[j]} {shift[j]:+.3f}" for j in d.order) + f"  (max |shift| {np.abs(shift).max():.3f})")

    print("\n=== Distance")
    for key in ("distance_gauss_pooled", "distance_t_pooled"):
        rc = np.median(fits[key]["R_c"], axis=0)
        rho = spearmanr(d.distance, rc)[0]
        print(f"  {key}: R_c medians {rc.min():.1f} to {rc.max():.1f} pc; Spearman(R_c, distance) = {rho:.2f}")
    lit = np.median(list(gauss_vs_student.R50_HR23.values()))
    print(f"  Hunt & Reffert 2023 median r50 of the nine clusters: {lit:.2f} pc")
    gauss = qq_check.residuals(d, fits["distance_gauss_pooled"], student_t=False)
    student = qq_check.residuals(d, fits["distance_t_pooled"], student_t=True)
    groups = {"RUWE<=1.4": d.ruwe <= qq_check.RUWE_CUT, "RUWE>1.4": d.ruwe > qq_check.RUWE_CUT}
    print(f"  stars: {', '.join(f'{k} {m.sum()}' for k, m in groups.items())}")
    for name, (zo, zr) in (("Gaussian", gauss), ("Student-t", student)):
        for g, m in groups.items():
            ps = []
            for thr in (2, 3, 4, 5):
                t_obs = np.mean(np.abs(zo[:, m]) > thr, axis=1)
                t_rep = np.mean(np.abs(zr[:, m]) > thr, axis=1)
                ps.append(f"|z|>{thr}: {np.mean(t_rep >= t_obs):.3f}")
            print(f"  {name:<9s} {g:<10s} p  " + "   ".join(ps))

    print("\n=== Pooling factor lambda_c = r^2 / (1 + r^2), r = sigma_c / tau")
    for key, p in pooling(fits).items():
        lam = p.pooling_factor()
        print(f"  {key:<12s} {lam.min():.3f} to {lam.max():.3f}   "
              + ", ".join(f"{d.names[j]} {lam[j]:.2f}" for j in d.order))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--refit", action="store_true", help="sample all models again instead of using the caches")
    args = parser.parse_args()

    style.apply()
    OUT.mkdir(exist_ok=True)
    d = load_data()
    fits = fit_all(d, refit=args.refit)
    met = pc.fits(d, refit=args.refit)
    z_obs = pc.standardized(d.mh, d)[0]
    checks = {key: pc.check(d, f, z_obs) for key, f in met.items()}

    z, lz_p, lz_u = rv_figure()
    metallicity_figure(d, checks)
    gauss_vs_student.depths_column(d, fits, (COLUMN, 5.4), OUT / "distance_depths.pdf")
    pooling_figures.pooling_comparison(d, pooling(fits), (COLUMN, 4.6), OUT / "pooling.pdf", compact=True)
    report_numbers(d, fits, met, checks, z, lz_p, lz_u)
    print(f"\nFigures written to {OUT}")


if __name__ == "__main__":
    main()
