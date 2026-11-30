# Presentation · Section 3: Results, Tests & Checks

Code and figures for the third part of the oral presentation (Laurent Vandebroek). Everything shown on these
slides is produced by the scripts in this folder from `data_prep/gaia_dr3_cluster.csv`.

## Run

```bash
conda env create -f environment.yml        # from the repository root, once
conda activate hierarchical-modeling-gaia-dr3
python Presentation/Results_Checks/pooling_figures.py
python Presentation/Results_Checks/bayes_factor.py      # nested sampling, ~7 min the first time (needs dynesty)
```

The first run samples all models (NUTS, 4 chains × 2000 draws, about a minute) and stores the posterior draws in
`.cache/` (not tracked by git). Later runs reuse them; pass `--refit` to sample again.

## Files

| File | Purpose |
| --- | --- |
| `models.py` | Data loading, the hierarchical models and their unpooled references (copied from the notebooks), cached fitting, pooling summaries |
| `style.py` | Plot style matching the slide deck |
| `pooling_figures.py` | Figures for the pooling results |
| `bayes_factor.py` | Bayes factor pooled vs unpooled for the Radial Velocity Model, evidences by nested sampling (dynesty) |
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

**`figures/bayes_factor_rv.png`** shows two Bayes factors for the Radial Velocity Model of
`first_hierarchical_model/radial_velocity`: v_i ~ N(vp_c, s_i² + σ_c²), vp_c ~ U(−50, 50), σ_c ~ LogNormal(μ, τ),
μ ~ N(0, w), τ ~ U(0.0001, 2). Left: pooled vs unpooled with the same w. The pooled model shares one (μ, τ); the
unpooled model gives every cluster its own (μ_c, τ_c) with the same priors, so each σ_c has the same prior in both
models and only the sharing differs. Right: the pooled model with width w against the pooled model with the model's
width w = 5. Each width (1, 2, 3, 5, 10, 20) has its own nested-sampling runs; the evidences are cached in `.cache/`,
pass `--rerun` to sample again (12 runs in parallel).

**`figures/bayes_factor_rv_evidence.png`** shows the same ln B (left) next to the two log evidences themselves
(right): both shrink as w grows, the pooled one by about ln 2 per doubling of w (one shared μ) and the unpooled one by
about 9 ln 2 (nine μ_c). Their gap is ln B, which is why ln B grows although both evidences get smaller.

## Model sources

- Distance: `distance_model/distance_model.ipynb` (Gaussian and Student-t, pooled and unpooled)
- Radial velocity: `first_hierarchical_model/radial_velocity/radial_velocity_numpyro.ipynb` (pooled) and
  `independent_radial_velocity_model.ipynb` (unpooled; fitted as one vectorised model, which has the same posterior
  because it factorises over clusters)
- Metallicity: `Metallicity Model/metallicity_model.ipynb` (pooled; the unpooled posterior is computed analytically
  under a flat prior, as in the notebook)
