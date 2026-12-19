# Written report: figures and numbers

`make_report_figures.py` produces the four figures of the written report as vector PDFs in `figures/` and prints
every number quoted in the text (posterior summaries and diagnostics of Table I, Bayes factors, predictive-check
p-values, pooling weights). It reuses the models and analysis code of `Presentation/Results_Checks`.

```bash
python Presentation/Results_Checks/RV_model/bayes_factor.py    # nested-sampling evidences, once (~10 min)
python Report/make_report_figures.py --refit                   # sample all models (~1 min), figures and numbers
python Report/make_report_figures.py                           # later runs: reuse the cached posteriors
```

| Figure | Content |
| --- | --- |
| `figures/rv_bayes_factor.pdf` | Bayes factor pooled vs unpooled radial-velocity model against the hyperprior width, and both log evidences |
| `figures/metallicity_ppc.pdf` | Metallicity residuals and chi^2 posterior predictive check, Gaussian vs Student-t + extra scatter |
| `figures/distance_depths.pdf` | Cluster depths, Gaussian vs Student-t distance model, with Hunt & Reffert (2023) for comparison |
| `figures/pooling.pdf` | Pooling weight of the population for every cluster and model |

Figures are drawn at about 1.5 times their printed width (column 3.4 in, page 7.1 in) and scaled down in LaTeX.
