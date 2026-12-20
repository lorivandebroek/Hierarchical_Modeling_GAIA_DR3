# Written report: figures

`make_report_figures.py` draws the four figures of the written report as vector PDFs in `figures/`, in the
report's format. It only plots: the analysis is in the model notebooks (section *Additional Analysis* at the end of
each), whose last cell saves the results used here to the model folder's `results/`. Every number quoted in the
report (posterior summaries and diagnostics of Table I, Bayes factors, predictive-check p-values, pooling weights)
is printed by those notebook sections.

```bash
# run the "Additional Analysis" section of the three notebooks first (writes their results/)
python Report/make_report_figures.py
```

| Figure | Content | Data |
| --- | --- | --- |
| `figures/rv_bayes_factor.pdf` | Bayes factor pooled vs unpooled radial-velocity model against the hyperprior width, and both log evidences | `first_hierarchical_model/radial_velocity/results/bayes_factor_rv.json` |
| `figures/metallicity_ppc.pdf` | Metallicity residuals and χ² posterior predictive check, Gaussian vs Student-t + extra scatter | `Metallicity Model/results/ppc.npz` |
| `figures/distance_depths.pdf` | Cluster depths, Gaussian vs Student-t distance model, with Hunt & Reffert (2023) for comparison | `distance_model/results/depths.npz` |
| `figures/pooling.pdf` | Pooling weight of the population for every cluster and model | the three `results/pooling.npz` (via `Presentation/pooling_figures.py`) |

Figures are drawn at about 1.5 times their printed width (column 3.4 in, page 7.1 in) and scaled down in LaTeX.
