"""Combined pooling figures of the three models (presentation, section 3: Results, Tests & Checks).

    figures/pooling_at_a_glance.png       unpooled vs pooled estimate per cluster, one panel per (Gaussian) model
    figures/pooling_comparison.png        all models in one view: where each cluster sits between "data decide"
                                          and "population decides", and hence how strongly it is pooled
    figures/pooling_comparison_slide.png  the same at the size it takes on the slide

The models are fitted in their notebooks; this script only plots. It reads the pooling summaries that the last
cell of each notebook writes (section "Additional Analysis"):

    distance_model/results/pooling.npz                           Distance Model, Gaussian and Student-t
    first_hierarchical_model/radial_velocity/results/pooling.npz  Radial Velocity Model
    Metallicity Model/results/pooling.npz                        Metallicity Model

    python Presentation/pooling_figures.py
"""

from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import NullLocator

import style

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
OUT = HERE / "figures"
SOURCES = {   # pooling summary key -> (file, entry in the file)
    "distance": ("distance_model/results/pooling.npz", "gauss"),
    "distance_t": ("distance_model/results/pooling.npz", "t"),
    "rv": ("first_hierarchical_model/radial_velocity/results/pooling.npz", "main"),
    "metallicity": ("Metallicity Model/results/pooling.npz", "main"),
}
FROM_SCALE = {"log10": lambda x: 10**x, "ln": np.exp, "identity": lambda x: x}


# --------------------------------------------------------------------------------------------- data
@dataclass
class Clusters:
    names: list           # cluster names, alphabetical (index order of all arrays)
    nstars: np.ndarray    # stars per cluster
    distance: np.ndarray  # rough distance per cluster [pc] (ordering and labels)

    @property
    def n(self):
        return len(self.names)

    @property
    def order(self):
        """Cluster indices from nearest to farthest."""
        return np.argsort(self.distance)

    def label(self, j):
        return f"{self.names[j].replace('_', ' ')}  ·  {self.distance[j]:.0f} pc"


@dataclass
class Pooling:
    """Unpooled vs pooled estimates of the pooled quantity of one model, as saved by its notebook.

    unpooled_pct, pooled_pct: 16/50/84 percentiles per cluster (physical units); mu, tau: posterior-median
    population mean and spread on the scale on which the population acts (log10 depth, ln dispersion,
    metallicity); r = sigma_c / tau and lam = r^2 / (1 + r^2) per cluster."""
    unpooled_pct: np.ndarray
    pooled_pct: np.ndarray
    mu: float
    tau: float
    r: np.ndarray
    lam: np.ndarray
    scale: str

    def band(self, k=1.0):
        """Population median and the central band mu +- k tau, in physical units."""
        f = FROM_SCALE[self.scale]
        return f(self.mu - k * self.tau), f(self.mu), f(self.mu + k * self.tau)


def load():
    """The clusters and the pooling summary of every model, from the notebooks' results/ files."""
    pools, clusters = {}, None
    for key, (path, entry) in SOURCES.items():
        if not (REPO / path).exists():
            raise SystemExit(f"{path} not found: run the section 'Additional Analysis' of that model's notebook first.")
        z = np.load(REPO / path)
        c = Clusters([str(x) for x in z["names"]], z["nstars"], z["distance"])
        if clusters is not None and (c.names != clusters.names or not np.allclose(c.distance, clusters.distance)):
            raise SystemExit(f"{path}: clusters differ from the other models")
        clusters = c
        pools[key] = Pooling(z[f"{entry}/unpooled_pct"], z[f"{entry}/pooled_pct"], float(z[f"{entry}/mu"]),
                             float(z[f"{entry}/tau"]), z[f"{entry}/r"], z[f"{entry}/lam"], str(z["scale"]))
    return clusters, pools


# --------------------------------------------------------------------------------------------- figure 1
def forest(ax, pool, d, log=False):
    """Per cluster (nearest at the top): unpooled (open) and pooled (filled) median with central 68% interval,
    on top of the population median and its 68% band."""
    lo, med, hi = pool.band()
    ax.axvspan(lo, hi, color=style.GOLD, alpha=0.25, lw=0, zorder=0)
    ax.axvline(med, color=style.GOLD_DARK, lw=1.8, ls="--", zorder=1)

    y = np.arange(d.n)[::-1]
    off = 0.17
    u_lo, u_med, u_hi = pool.unpooled_pct[:, d.order]
    p_lo, p_med, p_hi = pool.pooled_pct[:, d.order]
    for yi, a, b in zip(y, u_med, p_med):
        ax.plot([a, b], [yi + off, yi - off], color=style.HAIR, lw=1.2, zorder=2)
    ax.errorbar(u_med, y + off, xerr=[u_med - u_lo, u_hi - u_med], fmt="o", ms=6, mfc="white", mec=style.GREY,
                mew=1.5, ecolor=style.GREY, elinewidth=1.6, capsize=0, zorder=3)
    ax.errorbar(p_med, y - off, xerr=[p_med - p_lo, p_hi - p_med], fmt="o", ms=6, color=style.BLUE,
                elinewidth=1.8, capsize=0, zorder=4)

    ax.set_yticks(y, [d.label(j) for j in d.order])
    ax.set_ylim(-0.7, d.n - 0.3)
    ax.tick_params(axis="y", length=0)
    if log:
        ax.set_xscale("log")
        style.plain_log_axis(ax.xaxis)
    ax.grid(axis="x", color=style.HAIR, lw=0.7)
    ax.set_axisbelow(True)


def pooling_at_a_glance(d, pools):
    panels = [
        ("distance", "Line-of-sight depth  $R_c$  [pc]", True),
        ("rv", r"Internal velocity dispersion  $\sigma_v$  [km/s]", True),
        ("metallicity", "Mean metallicity  [M/H]  [dex]", False),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.7), sharey=True)
    for ax, (key, xlabel, log) in zip(axes, panels):
        forest(ax, pools[key], d, log)
        ax.set_title(style.MODEL_NAMES[key])
        ax.set_xlabel(xlabel)
    axes[0].set_xlim(3, 60)
    axes[1].set_xlim(1, 9)

    handles = [
        Line2D([], [], marker="o", ls="-", color=style.GREY, mfc="white", mew=1.5, ms=6, lw=1.6),
        Line2D([], [], marker="o", ls="-", color=style.BLUE, ms=6, lw=1.8),
        Line2D([], [], color=style.GOLD_DARK, ls="--", lw=1.8),
        Patch(color=style.GOLD, alpha=0.25),
    ]
    fig.legend(handles, ["Unpooled (each cluster alone)", "Pooled (hierarchical)", "Population median",
                         "Population 68% range"], loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.06, 1, 1), w_pad=2.0)
    fig.savefig(OUT / "pooling_at_a_glance.png")
    plt.close(fig)


# --------------------------------------------------------------------------------------------- figure 2
def lam(r):
    return r**2 / (1 + r**2)


def pooling_comparison(d, pools, figsize=(11.5, 4.9), path=None, compact=False):
    """One row per model, one dot per cluster. A cluster's position is r = sigma_c / tau: how uncertain its own
    estimate is (unpooled fit) relative to the spread between clusters. The background shows the weight the
    hierarchical model then gives to the population, lambda = r^2 / (1 + r^2) (exact for a normal hierarchy).
    compact=True: short labels and the size legend below the axes, for a single journal column."""
    rows = [
        ("distance", "Distance Model", dict(color=style.MODEL_COLOURS["distance"])),
        ("rv", "Radial Velocity Model", dict(color=style.MODEL_COLOURS["rv"])),
        ("metallicity", "Metallicity Model", dict(color=style.MODEL_COLOURS["metallicity"])),
        ("distance_t", "Distance Model\n(Student-t likelihood)",
         dict(facecolor="white", edgecolor=style.MODEL_COLOURS["distance"], linewidth=1.8)),
    ]
    if compact:
        names = ["Distance", "Radial\nvelocity", "Metallicity", "Distance\n(Student-t)"]
        rows = [(key, name, kw) for (key, _, kw), name in zip(rows, names)]
    ys = [3.0, 2.0, 1.0, -0.35]           # gap separates the Student-t row from the Gaussian models
    x_lo, x_hi = 0.008, 15.0

    fig, ax = plt.subplots(figsize=figsize)

    # background: weight of the population, from white (data decide) to gold (population decides)
    r_grid = np.geomspace(x_lo, x_hi, 600)
    cmap = LinearSegmentedColormap.from_list("pool", ["#FFFFFF", style.GOLD_TINT, style.GOLD])
    ax.imshow(lam(r_grid)[None, :], extent=(x_lo, x_hi, -1.0, 3.6), aspect="auto", cmap=cmap, vmin=0, vmax=1,
              alpha=0.75, zorder=0)
    ax.axvline(1.0, color=style.GOLD_DARK, lw=1.2, ls=(0, (4, 3)), zorder=1)
    ax.text(0.92, 0.33, "equal weight", color=style.GOLD_DARK, fontsize=9.5, va="center", ha="right")
    ax.axhline(0.33, color="white", lw=6, zorder=1)

    for (key, label, kw), y0 in zip(rows, ys):
        p = pools[key]
        r = p.r
        # spread overlapping dots vertically: alternate small offsets in order of r
        offsets = np.zeros(d.n)
        for rank, j in enumerate(np.argsort(r)):
            offsets[j] = (0.0, 0.17, -0.17)[rank % 3]
        ax.scatter(r, y0 + offsets, s=18 + 0.85 * d.nstars, alpha=0.92, zorder=3, **kw)
        if key == "distance_t" and not compact:   # compact: the clusters are named in the caption instead
            strong = [j for j in np.argsort(r) if lam(r[j]) > 0.5]
            for k, j in enumerate(strong):
                up = k % 2 == 0
                ax.annotate(d.names[j].replace("_", " "), (r[j], y0 + offsets[j]),
                            xytext=(0, 13 if up else -13), textcoords="offset points", ha="center",
                            va="bottom" if up else "top", fontsize=9, color=style.SLATE)

    ax.set_yticks(ys, [r[1] for r in rows])
    ax.tick_params(axis="y", length=0, labelsize=11.5)
    for tick, (_, _, kw) in zip(ax.get_yticklabels(), rows):
        colour = kw.get("color", kw.get("edgecolor"))
        tick.set_color(style.GOLD_DARK if colour == style.GOLD else colour)   # gold text is too pale on white
        tick.set_fontweight("bold")
    ax.set_ylim(-1.0, 3.6)
    ax.set_xscale("log")
    ax.set_xlim(x_lo, x_hi)
    style.plain_log_axis(ax.xaxis, subs=(1.0,))
    ax.set_xlabel(r"Own uncertainty / spread between clusters   $\sigma_c / \tau$" if compact else
                  r"Cluster's own uncertainty relative to the spread between clusters   $\sigma_c / \tau$")
    for side in ("left", "top", "right"):
        ax.spines[side].set_visible(False)

    # top axis: the same positions labelled with the population weight lambda(r)
    top = ax.twiny()
    top.set_xscale("log")
    top.set_xlim(ax.get_xlim())
    lam_ticks = [0.0001, 0.01, 0.1, 0.5, 0.9, 0.99]
    top.set_xticks([np.sqrt(l / (1 - l)) for l in lam_ticks], [f"{l:g}" for l in lam_ticks])
    top.xaxis.set_minor_locator(NullLocator())
    top.set_xlabel(r"Weight given to the population   $\lambda$" if compact else
                   r"Weight given to the population   $\lambda = (\sigma_c/\tau)^2 \,/\, [\,1 + (\sigma_c/\tau)^2\,]$",
                   labelpad=8)
    for side in ("left", "right", "bottom"):
        top.spines[side].set_visible(False)

    ax.text(x_lo * 1.2, 3.45, r"$\leftarrow$ data decide", color=style.SLATE, fontsize=10.5, style="italic", va="top")
    ax.text(x_hi / 1.2, 3.45, r"population decides $\rightarrow$", color=style.SLATE, fontsize=10.5,
            style="italic", ha="right", va="top")

    sizes = [50, 100, 150]
    handles = [ax.scatter([], [], s=18 + 0.85 * n, color=style.GREY, alpha=0.6) for n in sizes]
    if compact:
        ax.legend(handles, [f"{n} stars" for n in sizes], loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3,
                  handletextpad=0.4, columnspacing=1.6)
    else:
        ax.legend(handles, [f"{n} stars" for n in sizes], loc="upper left", bbox_to_anchor=(1.0, 0.95),
                  labelspacing=1.4, borderpad=0.8, handletextpad=0.8)
    fig.tight_layout()
    fig.savefig(path or OUT / "pooling_comparison.png")
    plt.close(fig)


# --------------------------------------------------------------------------------------------- main
def report(d, pools):
    print("\nPopulation (posterior medians):")
    for key, p in pools.items():
        lo, med, hi = p.band()
        print(f"  {key:<12s} median {med:8.3f}   68% range [{lo:.3f}, {hi:.3f}]   tau = {p.tau:.3f}")
    print("\nPer cluster, nearest first:  r = sigma_c / tau  and  lambda")
    print(f"  {'':<12s}" + "".join(f"{k:>18s}" for k in pools))
    for j in d.order:
        print(f"  {d.names[j]:<12s}" + "".join(f"{p.r[j]:10.3f}{p.lam[j]:8.2f}" for p in pools.values()))


def main():
    style.apply()
    OUT.mkdir(exist_ok=True)
    d, pools = load()
    pooling_at_a_glance(d, pools)
    pooling_comparison(d, pools)
    pooling_comparison(d, pools, figsize=(7.7, 4.45), path=OUT / "pooling_comparison_slide.png")
    report(d, pools)
    print(f"\nFigures written to {OUT}")


if __name__ == "__main__":
    main()
