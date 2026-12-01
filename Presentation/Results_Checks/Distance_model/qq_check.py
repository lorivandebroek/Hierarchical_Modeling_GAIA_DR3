"""Posterior predictive QQ check of the Distance Model: are the parallax outliers unresolved binaries?

Same check as distance_model/distance_model.ipynb ("Are the outliers binaries?"), restyled for the slides. For every
posterior draw, the standardized residual of each star
    z_i = (parallax_i - omega_c) / sqrt(s_c^2 + sigma_i^2),     s_c = omega_c^2 R_c / 1000   (depth in parallax)
is compared with residuals replicated from the model (standard normal for the Gaussian likelihood, Student-t_nu for
the Student-t likelihood). Stars are split by RUWE: <= 1.4 (single-star astrometry) and > 1.4 (likely unresolved
binaries). Test statistic: the share of stars with |z| > 3, with p = P(T_rep >= T_obs).

QQ plot: the k-th smallest observed residual against the k-th smallest replicated one (median over draws); the band
is the 95% range of the k-th smallest replicated residual, i.e. how much a dataset that fits perfectly would wiggle.

    python Presentation/Results_Checks/Distance_model/qq_check.py
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # shared modules in Results_Checks/
import style  # noqa: E402
from models import fit_all, load_data  # noqa: E402

OUT = Path(__file__).resolve().parent / "figures"
N_DRAWS, SEED, THRESHOLD, RUWE_CUT = 1000, 0, 3.0, 1.4
GROUPS = [("RUWE ≤ 1.4", "single stars", style.DECK_BLUE), ("RUWE > 1.4", "likely binaries", style.GOLD_DARK)]


def residuals(d, post, student_t):
    """Observed and replicated standardized residuals, both (draws x stars), as in the notebook."""
    rng = np.random.default_rng(SEED)
    idx = rng.choice(len(post["mu"]), N_DRAWS, replace=False)
    omega, R = post["omega_clust"][idx], post["R_c"][idx]
    scale = np.sqrt((omega**2 * R / 1000)[:, d.idx] ** 2 + d.plx_err**2)
    z_obs = (d.plx - omega[:, d.idx]) / scale
    z_rep = rng.standard_t(post["nu"][idx][:, None], z_obs.shape) if student_t else rng.standard_normal(z_obs.shape)
    return z_obs, z_rep


def tail_test(z_obs, z_rep, m):
    t_obs = np.mean(np.abs(z_obs[:, m]) > THRESHOLD, axis=1)
    t_rep = np.mean(np.abs(z_rep[:, m]) > THRESHOLD, axis=1)
    return t_obs.mean(), t_rep.mean(), np.mean(t_rep >= t_obs)


def fmt_p(p):
    return f"p < {1 / N_DRAWS:g}" if p == 0 else f"p = {p:.3f}" if p < 0.1 else f"p = {p:.2f}"


def qq_panel(ax, d, z_obs, z_rep, title, lim, aspect="equal", show_p=True):
    masks = [d.ruwe <= RUWE_CUT, d.ruwe > RUWE_CUT]
    ax.plot([-lim, lim], [-lim, lim], color=style.INK, lw=1, ls=(0, (4, 3)), zorder=1)
    for (label, kind, colour), m in zip(GROUPS, masks):
        obs = np.median(np.sort(z_obs[:, m], axis=1), axis=0)
        rep = np.sort(z_rep[:, m], axis=1)
        expected = np.median(rep, axis=0)
        lo, hi = np.percentile(rep, [2.5, 97.5], axis=0)
        ax.fill_between(expected, lo, hi, color=colour, alpha=0.16, lw=0, zorder=2)
        ax.plot(expected, obs, "o", ms=3.2, color=colour, alpha=0.9, zorder=3,
                label=f"{label}: {kind} ({m.sum()})" + (f",  {fmt_p(tail_test(z_obs, z_rep, m)[2])}" if show_p else ""))
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect(aspect)
    ax.set_xlabel("Predicted quantile of $z$  (simulated from the model)")
    ax.set_ylabel("Observed quantile of $z$")
    ax.set_title(title, fontsize=12.5)
    ax.legend(loc="upper left", fontsize=9, markerscale=1.8, handletextpad=0.3)
    ax.grid(color=style.HAIR, lw=0.6)
    ax.set_axisbelow(True)
    if show_p:
        ax.text(0.97, 0.03, f"p: share of simulated datasets with at least as\nmany outliers ($|z| > {THRESHOLD:g}$) as the real data",
                transform=ax.transAxes, ha="right", va="bottom", fontsize=8.5, color=style.SLATE)


def figure(d, gauss, student, path, figsize=(11.5, 5.6), aspect="equal", show_p=True):
    """show_p=False leaves the p-values out of the legend (when they are shown in a table next to the figure)."""
    fig, (left, right) = plt.subplots(1, 2, figsize=figsize)
    qq_panel(left, d, *gauss, "Gaussian likelihood", lim=7, aspect=aspect, show_p=show_p)
    qq_panel(right, d, *student, "Student-t likelihood", lim=15, aspect=aspect, show_p=show_p)
    fig.tight_layout(w_pad=3.0)
    fig.savefig(path)
    plt.close(fig)


def main():
    style.apply()
    OUT.mkdir(exist_ok=True)
    d = load_data()
    fits = fit_all(d)
    gauss = residuals(d, fits["distance_gauss_pooled"], student_t=False)
    student = residuals(d, fits["distance_t_pooled"], student_t=True)

    figure(d, gauss, student, OUT / "qq_check.png")

    nu = fits["distance_t_pooled"]["nu"]
    print(f"Student-t: nu = {np.median(nu):.2f} [{np.percentile(nu, 5):.2f}, {np.percentile(nu, 95):.2f}]")
    for name, (z_obs, z_rep) in [("Gaussian", gauss), ("Student-t", student)]:
        for (label, _, _), m in zip(GROUPS, [d.ruwe <= RUWE_CUT, d.ruwe > RUWE_CUT]):
            f_obs, f_rep, p = tail_test(z_obs, z_rep, m)
            print(f"  {name:<10s} {label}: |z| > 3 observed {f_obs:.3f}, predicted {f_rep:.3f}, {fmt_p(p)}")
    print(f"Figure written to {OUT / 'qq_check.png'}")


if __name__ == "__main__":
    main()
