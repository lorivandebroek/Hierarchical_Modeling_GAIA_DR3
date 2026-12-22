# PopModeling_Clusters_GAIA_DR3
Bayesian Hierarchical Modeling of Stellar Clusters using GAIA's DR3 data set.

## Repository structure

| Folder | Content |
| --- | --- |
| `data_prep/` | Gaia DR3 member selection and the data file used by all models (`gaia_dr3_cluster.csv`) |
| `distance_model/` | Distance Model (cluster distances and line-of-sight depths from parallaxes), Gaussian and Student-t |
| `radial_velocity/` | Radial Velocity Model: NumPyro notebooks, pooled-vs-independent comparison (`model_comparasion.ipynb`); the first zeus-based versions are in `first_hierarchical_model/` |
| `Metallicity Model/` | Metallicity Model (cluster mean metallicities), model checks and extended likelihoods |
| `Presentation/` | Figures combining the three models (pooling), for the presentation |
| `Report/` | The figures of the written report, in the report's format |

All analysis is in the model notebooks. The repo's notebooks include pipelines for Gaia DR3 data preparation, distance modeling, radial-velocity modeling, metallicity modeling, and scripts for combining model results for figures and reports.

