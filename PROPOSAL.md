# Hierarchical Bayesian Inference of Stellar Clusters

**Visva Loganathan, Laurent Vandebroek, Diego Radillo**  
Bayesian Statistics & Data Analysis · ETH Zürich, HS 2026

## Data

We use Gaia DR3 observations of confirmed member stars of a selected open star cluster [1]. For each star, we consider its G-band magnitude, BP − RP colour, radial velocity, parallax angle, and the corresponding measurement uncertainties. These quantities determine the position of each star in the Hertzsprung-Russel diagram.

## Model Structure

We construct a two-level Bayesian hierarchical model that connects star-level observations from Gaia DR3 to cluster-level physical properties, and ultimately pools these properties into galactic population distributions for stellar clusters. This framework simultaneously infers four core physical characteristics for each cluster: age $\tau$, total stellar mass $M$ of the cluster, metallicity $\eta$, and intrinsic velocity dispersion $\sigma_v$.

At the star-level, observations are modeled as generative draws from physical predictions corrupted by measurement uncertainties. Direct kinematic and spectroscopic measurements, such as stellar radial velocity $\hat{v}_r$ and metallicity $\hat{\eta}$, constrain the cluster bulk motion $v_{\mathrm{cluster}}$, intrinsic dispersion $\sigma_v$, and mean cluster metallicity $\eta_{\mathrm{cluster}}$:

$$
\hat{v}_r \sim \mathcal{N}\!\left(v_{\mathrm{cluster}},\,\sigma_v^2 + \sigma_{v_r}^2\right),
\qquad
\hat{\eta} \sim \mathcal{N}\!\left(\eta_{\mathrm{cluster}},\,\sigma_\eta^2\right)
\tag{1}
$$

where we assume physical dispersion and measurement noise add in quadrature. Photometric and geometric data are modeled jointly to break distance-age degeneracies. The observed parallax $\hat{\vartheta}$ anchors the cluster distance $d$ via $\hat{\vartheta} \sim \mathcal{N}(1000/d,\,\sigma_\vartheta^2)$, establishing the distance modulus. Absolute magnitudes and colors ($BP-RP$) are evaluated against a theoretical isochrone function $f_{\mathrm{iso}}$ parameterized by cluster age $\tau$, metallicity $\eta$, and individual stellar mass $m$ on a Hertzsprung-Russel diagram:

$$
\mathbf{y}_{\mathrm{phot}} \sim \mathcal{N}\!\left(f_{\mathrm{iso}}(m,\tau,\eta),\,\boldsymbol{\Sigma}_{\mathrm{phot}}\right)
\tag{2}
$$

The total cluster mass is evaluated by summing the individual star masses $M=\sum m$, which are inferred from the isochrone fit.

At the population level, the inferred cluster parameters $(\tau,M,\eta,\sigma_v)$ across all sample clusters are hierarchically fed into overarching galactic disk distributions:

$$
\tau \sim \mathcal{N}(\mu_\tau,\sigma_\tau^2),
\qquad
M \sim \mathcal{N}(\mu_M,\sigma_M^2)
\tag{3}
$$

$$
\eta \sim \mathcal{N}(\mu_\eta,\sigma_\eta^2),
\qquad
\sigma_v \sim \mathcal{N}(\mu_{\sigma_v},\tau_{\sigma_v}^2)
\tag{4}
$$

By fitting these hyper-parameters simultaneously across the dataset, the hierarchical structure does a partial pooling on our stellar cluster inferences from the star dataset, allowing clusters with higher measurement noise to borrow statistical strength from the ensemble while uncovering the broader physical distributions of stellar clusters in the solar neighborhood.

## Model checking

We use prior predictive checks and posterior predictive checks like in the exercises to examine our model. In addition we plan to use test statistics and other model checks to evaluate the goodness of our fit.

## Expected results

The resulting distribution could be used to discuss properties and development of selected open stellar clusters. Our results could be compared to literature results about open stellar clusters in the milky way [2], or discussed in the context of cluster dynamics [3].

## References

1. European Space Agency, [Gaia archive](https://gea.esac.esa.int/archive/) (visited on 10/19/2026).
2. L. Li, Z. Shao, Z. Li, and X. Fu, *The Astronomical Journal* **170**, 288 (2025).
3. M. S. Angelo, J. F. C. J. Santos, W. J. B. Corradi, and F. F. S. Maia, *Monthly Notices of the Royal Astronomical Society* **539**, 2513–2536 (2025).
