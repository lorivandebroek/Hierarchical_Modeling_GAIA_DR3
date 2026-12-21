# Written report: figures

`make_report_figures.py` draws the five figures of the written report as vector PDFs in `figures/`, in the
report's format. It only plots: the analysis is in the model notebooks (section *Additional Analysis* at the end of
each), whose last cell saves the results used here to the model folder's results folder (`results_dist/`, `results_rv/`, `results_mh/`). Every number quoted in the
report (posterior summaries and diagnostics of Table I, Bayes factors, predictive-check p-values, pooling weights)
is printed by the notebooks.

```bash
# run the "Additional Analysis" section of the three notebooks first (writes their results_* folders)
python Report/make_report_figures.py
```

| Figure | Content | Data |
| --- | --- | --- |
| `figures/rv_bayes_factor.pdf` | Bayes factor pooled vs unpooled radial-velocity model against the hyperprior width, and both log evidences | `radial_velocity/results_rv/bayes_factor_rv.json` |
| `figures/metallicity_ppc.pdf` | Metallicity residuals and χ² posterior predictive check, Gaussian vs Student-t + extra scatter | `Metallicity Model/results_mh/ppc.npz` |
| `figures/distance_depths.pdf` | Cluster depths, Gaussian vs Student-t distance model, with Hunt & Reffert (2023) for comparison | `distance_model/results_dist/depths.npz` |
| `figures/pooling_at_a_glance.pdf` | Unpooled vs pooled estimate per cluster for the three Gaussian models (report version of `Presentation/figures/pooling_at_a_glance.png`: full page width, larger text, no distances in the labels) | the three `results_*/pooling.npz` |
| `figures/pooling.pdf` | Pooling weight of the population for every cluster and model | the three `results_*/pooling.npz` (via `Presentation/pooling_figures.py`) |

Figures are drawn at about 1.5 times their printed width (column 3.4 in, page 7.1 in) and scaled down in LaTeX.
