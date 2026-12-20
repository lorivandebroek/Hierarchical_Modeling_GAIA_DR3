# Presentation · Section 3: Results, Tests & Checks

Figures that combine the three models for the third part of the oral presentation (Laurent Vandebroek). All
analysis, including every single-model figure shown on the slides, is in the model notebooks, in the section
*Additional Analysis (from the presentation and report)* at the end of each:

| Notebook | Slide content |
| --- | --- |
| `distance_model/distance_model.ipynb` | Depths vs Hunt & Reffert (2023), QQ check by RUWE, parallax fits, Gaussian vs Student-t |
| `first_hierarchical_model/radial_velocity/model_comparasion.ipynb` | Degree of pooling, Bayes factor against the hyperprior width, log evidences |
| `Metallicity Model/metallicity_model.ipynb` | Four likelihoods, residuals and χ² posterior predictive check, per-cluster residuals |

The last cell of each of these sections saves the model's pooling summary to `results/pooling.npz` in the model
folder. This folder only reads those files and plots; it fits no models.

## Run

```bash
conda env create -f environment.yml        # from the repository root, once
conda activate hierarchical-modeling-gaia-dr3
# run the "Additional Analysis" section of the three notebooks first (writes results/pooling.npz)
python Presentation/pooling_figures.py
```

## Files

| File | Purpose |
| --- | --- |
| `pooling_figures.py` | Combined pooling figures of the three models (`figures/`) |
| `style.py` | Plot style matching the slide deck (also used by `Report/make_report_figures.py`) |

## Figures

**`figures/pooling_at_a_glance.png`** shows unpooled versus hierarchically pooled estimates for the three
Gaussian models: the line-of-sight depth (Distance Model), the internal velocity dispersion (Radial Velocity Model)
and the mean metallicity (Metallicity Model). For each cluster (nearest at the top) the open marker is the fit of
that cluster alone and the filled marker the hierarchical fit, both as posterior median with central 68% interval.
The gold band is the population median and 68% range.

**`figures/pooling_comparison.png`** puts all models in one view. Each dot is a cluster, placed at
r = σ_c / τ: the uncertainty of its own (unpooled) estimate relative to the spread between clusters, both on the
scale on which the population acts (log₁₀ depth, ln dispersion, metallicity). For a normal hierarchy the pooled
estimate is a weighted average with weight λ = r² / (1 + r²) on the population mean (top axis, gold background).
The Student-t distance model is shown as a separate row for comparison. **`figures/pooling_comparison_slide.png`**
is the same figure at the size it takes on the slide.
