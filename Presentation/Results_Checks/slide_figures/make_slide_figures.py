"""The section-3 figures redrawn at the size they take on the slides (inches), so text appears at its true size.

Same plotting code as the scripts in RV_model/, Metallicity_model/, Distance_model/ and pooling_figures.py, only with
the figure sizes of the slimmed-down slides (figure across the full slide width, no text panel beside it).

    python Presentation/Results_Checks/slide_figures/make_slide_figures.py     # uses the cached fits and evidences
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for sub in ("", "RV_model", "Metallicity_model", "Distance_model"):
    sys.path.insert(0, str(ROOT / sub))

import numpy as np  # noqa: E402

import bayes_factor  # noqa: E402
import pooling_figures  # noqa: E402
import predictive_check  # noqa: E402
import qq_check  # noqa: E402
import style  # noqa: E402
from models import fit_all, load_data  # noqa: E402

OUT = Path(__file__).resolve().parent / "figures"
FULL = 11.8        # width of a figure across the slide (frame 12.13 in minus padding)
SIZES = {"rv": (FULL, 4.3), "metallicity": (FULL, 4.45), "distance": (8.7, 4.4), "pooling": (7.7, 4.45)}


def main():
    style.apply()
    OUT.mkdir(exist_ok=True)
    d = load_data()
    fits = fit_all(d)

    z = json.loads(bayes_factor.CACHE.read_text())
    lz_p = np.array([z[f"pooled w={w:g}"][0] for w in bayes_factor.WIDTHS])
    lz_u = np.array([z[f"unpooled w={w:g}"][0] for w in bayes_factor.WIDTHS])
    bayes_factor.figure_evidence(lz_p - lz_u, lz_p, lz_u, SIZES["rv"], OUT / "rv_bayes_factor.png")

    met = predictive_check.fits(d)
    z_obs = predictive_check.standardized(d.mh, d)[0]
    checks = {key: predictive_check.check(d, f, z_obs) for key, f in met.items()}
    predictive_check.slide_figures(d, z_obs, checks, OUT, SIZES["metallicity"])

    gauss = qq_check.residuals(d, fits["distance_gauss_pooled"], student_t=False)
    student = qq_check.residuals(d, fits["distance_t_pooled"], student_t=True)
    qq_check.figure(d, gauss, student, OUT / "distance_qq_check.png", SIZES["distance"], aspect="auto",
                    show_p=False)   # the p-values are in the table next to the figure

    pooling_figures.pooling_comparison(d, pooling_figures.pooling(fits), SIZES["pooling"],
                                       OUT / "pooling_comparison.png")
    print(f"Figures written to {OUT}")


if __name__ == "__main__":
    main()
