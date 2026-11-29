# Presentation · Section 3: Results, Tests & Checks

Code and figures for the third part of the oral presentation (Laurent Vandebroek). Everything shown on these
slides is produced by the scripts in this folder from `data_prep/gaia_dr3_cluster.csv`.

## Run

```bash
conda env create -f environment.yml        # from the repository root, once
conda activate hierarchical-modeling-gaia-dr3
python Presentation/Results_Checks/pooling_figures.py
```

The first run samples all models (NUTS, 4 chains × 2000 draws, about a minute) and stores the posterior draws in
`.cache/` (not tracked by git). Later runs reuse them; pass `--refit` to sample again.

## Files

| File | Purpose |
| --- | --- |
| `models.py` | Data loading, the hierarchical models and their unpooled references (copied from the notebooks), cached fitting, pooling summaries |
| `style.py` | Plot style matching the slide deck |
| `pooling_figures.py` | Figures for the pooling results |
| `figures/` | Generated figures used on the slides |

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
The Student-t distance model is shown as a separate row for comparison.

## Model sources

- Distance: `distance_model/distance_model.ipynb` (Gaussian and Student-t, pooled and unpooled)
- Radial velocity: `first_hierarchical_model/radial_velocity/radial_velocity_numpyro.ipynb` (pooled) and
  `independent_radial_velocity_model.ipynb` (unpooled; fitted as one vectorised model, which has the same posterior
  because it factorises over clusters)
- Metallicity: `Metallicity Model/metallicity_model.ipynb` (pooled; the unpooled posterior is computed analytically
  under a flat prior, as in the notebook)
