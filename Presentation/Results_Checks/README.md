# Presentation · Section 3: Results, Tests & Checks

Code and figures for the third part of the oral presentation (Laurent Vandebroek). Everything shown on these
slides is produced by the scripts in this folder from `data_prep/gaia_dr3_cluster.csv`.

## Run

```bash
conda env create -f environment.yml        # from the repository root, once
conda activate hierarchical-modeling-gaia-dr3
python Presentation/Results_Checks/pooling_figures.py
python Presentation/Results_Checks/RV_model/bayes_factor.py          # nested sampling, ~7 min the first time (needs dynesty)
python Presentation/Results_Checks/Metallicity_model/predictive_check.py   # ~30 s; fits the three extended models once
python Presentation/Results_Checks/Distance_model/qq_check.py           # seconds, uses the cached fits
python Presentation/Results_Checks/Distance_model/gauss_vs_student.py   # depths and parallax fits, Gaussian vs Student-t
python Presentation/Results_Checks/slide_figures/make_slide_figures.py  # the slide figures at their size on the slides
```

The first run samples all models (NUTS, 4 chains × 2000 draws, about a minute) and stores the posterior draws in
`.cache/` (not tracked by git). Later runs reuse them; pass `--refit` to sample again.

## Files

| File | Purpose |
| --- | --- |
| `models.py` | Data loading, the hierarchical models and their unpooled references (copied from the notebooks), cached fitting, pooling summaries |
| `style.py` | Plot style matching the slide deck |
| `pooling_figures.py` | Figures for the pooling results of all models (`figures/`) |
| `RV_model/bayes_factor.py` | Bayes factor pooled vs unpooled for the Radial Velocity Model, evidences by nested sampling (dynesty) |
| `Metallicity_model/predictive_check.py` | Posterior predictive checks of the Metallicity Model for four likelihoods (Gaussian, ± extra scatter, Student-t, ± extra scatter) |
| `Distance_model/qq_check.py` | Posterior predictive QQ check of the Distance Model, split by RUWE (are the outliers binaries?) |
| `Distance_model/gauss_vs_student.py` | Distance Model, Gaussian vs Student-t: cluster depths R_c and per-cluster parallax fits (slide size) |
| `slide_figures/make_slide_figures.py` | The figures of slides 14–18 redrawn at the size they take on the slides (full slide width, no text panel), so the text in them appears at its true size |

Each script writes its figures to the `figures/` folder next to it.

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

**`RV_model/figures/bayes_factor_rv.png`** shows two Bayes factors for the Radial Velocity Model of
`first_hierarchical_model/radial_velocity`: v_i ~ N(vp_c, s_i² + σ_c²), vp_c ~ U(−50, 50), σ_c ~ LogNormal(μ, τ),
μ ~ N(0, w), τ ~ U(0.0001, 2). Left: pooled vs unpooled with the same w. The pooled model shares one (μ, τ); the
unpooled model gives every cluster its own (μ_c, τ_c) with the same priors, so each σ_c has the same prior in both
models and only the sharing differs. Right: the pooled model with width w against the pooled model with the model's
width w = 5. Each width (1, 2, 3, 5, 10, 20) has its own nested-sampling runs; the evidences are cached in `.cache/`,
pass `--rerun` to sample again (12 runs in parallel).

**`RV_model/figures/bayes_factor_rv_evidence.png`** shows the same ln B (left) next to the two log evidences themselves
(right): both shrink as w grows, the pooled one by about ln 2 per doubling of w (one shared μ) and the unpooled one by
about 9 ln 2 (nine μ_c). Their gap is ln B, which is why ln B grows although both evidences get smaller.

**Metallicity Model** (`Metallicity_model/figures/`). Four likelihoods: Gaussian (the notebook), Gaussian with an
extra scatter s added to the Gaia errors, Student-t (ν ~ Gamma(2, 0.1)), and Student-t with extra scatter
(s ~ HalfNormal(0.5) dex); everything else as in the notebook. Two checks:
- residuals z_i = ([M/H]_i − cluster median) / σ_i, computed from the data alone (bars, identical in every figure)
  against the same statistic of replicated data (lines);
- χ² posterior predictive check on quantile residuals q_i = Φ⁻¹(F(mh_i)), which are N(0, 1) under any correct
  likelihood; for the Gaussian model this is the χ² of the notebook.

| Figure | Content |
| --- | --- |
| `slide_1_gaussian.png` | Residuals of all stars (log scale) and the χ² check per cluster, Gaussian model |
| `slide_2_student_t_scatter.png` | The same for the Student-t model with extra scatter (Gaussian dashed for reference) |
| `backup_models.png` | Residuals for Gaussian + scatter, Student-t, Student-t + scatter, with fitted ν, s and χ²/n |
| `backup_clusters.png` | Residuals per cluster (zoomed in), Gaussian against Student-t + scatter |

The script prints the summary numbers: χ²/n with its tail probability, the robust width of z (bulk) and the share
of stars with |z| > 5 (tails) with their tail probabilities, and the coverage of the 68% and 95% predictive intervals.

**`Distance_model/figures/qq_check.png`** reproduces the check "Are the outliers binaries?" of the distance
notebook for the Gaussian and Student-t pooled models. Each panel is a QQ plot of the standardized parallax residuals
z_i = (ϖ_i − ω_c) / √(s_c² + σ_i²), observed against replicated from the model, split by RUWE (≤ 1.4 single stars,
> 1.4 likely unresolved binaries); the bands are the 95% range of replicated data. The text gives the share of stars
with |z| > 3, observed against predicted, with p = P(T_rep ≥ T_obs).

## Model sources

- Distance: `distance_model/distance_model.ipynb` (Gaussian and Student-t, pooled and unpooled)
- Radial velocity: `first_hierarchical_model/radial_velocity/radial_velocity_numpyro.ipynb` (pooled) and
  `independent_radial_velocity_model.ipynb` (unpooled; fitted as one vectorised model, which has the same posterior
  because it factorises over clusters)
- Metallicity: `Metallicity Model/metallicity_model.ipynb` (pooled; the unpooled posterior is computed analytically
  under a flat prior, as in the notebook)
