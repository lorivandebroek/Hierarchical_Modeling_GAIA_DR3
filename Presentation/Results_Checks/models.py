"""Data loading, the hierarchical models and their unpooled references, and a cached fitting routine.

The model definitions and priors are copied from the project notebooks:

    distance         distance_model/distance_model.ipynb
    radial velocity  first_hierarchical_model/radial_velocity/radial_velocity_numpyro.ipynb      (pooled)
                     first_hierarchical_model/radial_velocity/independent_radial_velocity_model.ipynb (unpooled)
    metallicity      Metallicity Model/metallicity_model.ipynb

Every figure script in this folder calls `fit_all()`, which samples all models once with NUTS and stores the
posterior draws in `.cache/` so that restyling a figure does not require refitting.
"""

import os
from dataclasses import dataclass
from pathlib import Path

N_CHAINS = 4
os.environ.setdefault("XLA_FLAGS", f"--xla_force_host_platform_device_count={N_CHAINS}")

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import numpyro  # noqa: E402
import numpyro.distributions as dist  # noqa: E402
import pandas as pd  # noqa: E402
from numpyro.infer import MCMC, NUTS  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
DATA_PATH = REPO / "data_prep" / "gaia_dr3_cluster.csv"
CACHE_PATH = HERE / ".cache" / "posterior_samples.npz"
NUM_WARMUP, NUM_SAMPLES = 1000, 2000


# --------------------------------------------------------------------------------------------- data
@dataclass
class ClusterData:
    names: list          # cluster names, alphabetical (index order of all arrays)
    idx: np.ndarray      # cluster index of every star
    nstars: np.ndarray   # stars per cluster
    distance: np.ndarray # rough distance per cluster [pc] from the median parallax (for ordering/labels)
    order: np.ndarray    # cluster indices sorted from nearest to farthest
    plx: np.ndarray
    plx_err: np.ndarray
    rv: np.ndarray
    rv_err: np.ndarray
    mh: np.ndarray
    mh_err: np.ndarray   # symmetrised GSP-Spec uncertainty, (upper - lower) / 2
    ruwe: np.ndarray

    @property
    def n(self):
        return len(self.names)

    def label(self, j):
        return f"{self.names[j].replace('_', ' ')}  ·  {self.distance[j]:.0f} pc"


def load_data(path=DATA_PATH):
    df = pd.read_csv(path)
    idx, names = pd.factorize(df["cluster_name"], sort=True)
    plx = df["parallax"].to_numpy()
    distance = np.array([1000.0 / np.median(plx[idx == j]) for j in range(len(names))])
    return ClusterData(
        names=[str(x) for x in names], idx=idx, nstars=np.bincount(idx), distance=distance,
        order=np.argsort(distance), plx=plx, plx_err=df["parallax_error"].to_numpy(),
        rv=df["radial_velocity"].to_numpy(), rv_err=df["radial_velocity_error"].to_numpy(),
        mh=df["mh_gspspec"].to_numpy(),
        mh_err=(df["mh_gspspec_upper"].to_numpy() - df["mh_gspspec_lower"].to_numpy()) / 2,
        ruwe=df["ruwe"].to_numpy(),
    )


# --------------------------------------------------------------------------------------------- models
def distance_pooled(plx, plx_err, ci, n, student_t=False):
    mu = numpyro.sample("mu", dist.Uniform(-2, 4))                    # population mean of log10(R_c / pc)
    log_tau = numpyro.sample("log_tau", dist.Uniform(-3, 0))          # log10 of the population spread [dex]
    nu = numpyro.sample("nu", dist.Gamma(2.0, 0.1)) if student_t else None
    omega = numpyro.sample("omega_clust", dist.Uniform(0.1, 100).expand([n]))
    numpyro.factor("uniform_D_prior", -2.0 * jnp.sum(jnp.log(omega)))  # Jacobian: uniform prior on D_c
    numpyro.deterministic("D_c", 1000.0 / omega)
    log_R = numpyro.sample("log_R_c", dist.Normal(mu, 10**log_tau).expand([n]))
    R = numpyro.deterministic("R_c", 10**log_R)
    scale = jnp.sqrt((omega**2 * R / 1000)[ci] ** 2 + plx_err**2)    # depth in parallax + measurement error
    like = dist.StudentT(nu, omega[ci], scale) if student_t else dist.Normal(omega[ci], scale)
    numpyro.sample("obs", like, obs=plx)


def distance_unpooled(plx, plx_err, ci, n, student_t=False):
    nu = numpyro.sample("nu", dist.Gamma(2.0, 0.1)) if student_t else None
    omega = numpyro.sample("omega_clust", dist.Uniform(0.1, 100).expand([n]))
    numpyro.factor("uniform_D_prior", -2.0 * jnp.sum(jnp.log(omega)))
    numpyro.deterministic("D_c", 1000.0 / omega)
    log_R = numpyro.sample("log_R_c", dist.Uniform(-2, 4).expand([n]))  # independent broad prior per cluster
    R = numpyro.deterministic("R_c", 10**log_R)
    scale = jnp.sqrt((omega**2 * R / 1000)[ci] ** 2 + plx_err**2)
    like = dist.StudentT(nu, omega[ci], scale) if student_t else dist.Normal(omega[ci], scale)
    numpyro.sample("obs", like, obs=plx)


def rv_pooled(v, v_err, ci, n):
    mu_pop = numpyro.sample("mu_pop", dist.Normal(0, 5))
    tau_pop = numpyro.sample("tau_pop", dist.Uniform(0.0001, 2.0))
    with numpyro.plate("clusters", n):
        vp = numpyro.sample("vp_cluster", dist.Normal(0, 10))
        sigma = numpyro.sample("sigma_cluster", dist.LogNormal(mu_pop, tau_pop))
    numpyro.sample("obs", dist.Normal(vp[ci], jnp.sqrt(v_err**2 + sigma[ci] ** 2)), obs=v)


def rv_unpooled(v, v_err, ci, n):
    # Nine independent fits; the joint posterior factorises over clusters, so one vectorised fit is equivalent.
    with numpyro.plate("clusters", n):
        vp = numpyro.sample("vp_cluster", dist.Normal(0, 10))
        sigma = numpyro.sample("sigma_cluster", dist.HalfNormal(10))
    numpyro.sample("obs", dist.Normal(vp[ci], jnp.sqrt(v_err**2 + sigma[ci] ** 2)), obs=v)


def met_pooled(mh, mh_err, ci, n):
    mu_pop = numpyro.sample("mu_pop", dist.Uniform(-2.0, 2.0))
    tau_pop = numpyro.sample("tau_pop", dist.Uniform(0.0, 0.5))
    theta = numpyro.sample("theta", dist.Normal(mu_pop, tau_pop).expand([n]))
    numpyro.sample("mh_obs", dist.Normal(theta[ci], mh_err), obs=mh)


def met_unpooled(d, n_draws, seed):
    """Flat prior per cluster: the posterior is Normal(inverse-variance weighted mean, V_j), as in the notebook."""
    rng = np.random.default_rng(seed)
    out = np.empty((n_draws, d.n))
    for j in range(d.n):
        w = 1.0 / d.mh_err[d.idx == j] ** 2
        V = 1.0 / w.sum()
        out[:, j] = rng.normal(V * np.sum(w * d.mh[d.idx == j]), np.sqrt(V), n_draws)
    return {"theta": out}


# --------------------------------------------------------------------------------------------- fitting
def _run(name, model, seed, *args, **kwargs):
    mcmc = MCMC(NUTS(model), num_warmup=NUM_WARMUP, num_samples=NUM_SAMPLES, num_chains=N_CHAINS,
                chain_method="parallel", progress_bar=False)
    mcmc.run(jax.random.key(seed), *args, **kwargs)
    by_chain = mcmc.get_samples(group_by_chain=True)
    rhat = max(float(np.max(numpyro.diagnostics.split_gelman_rubin(np.asarray(v)))) for v in by_chain.values())
    n_div = int(np.sum(mcmc.get_extra_fields()["diverging"]))
    print(f"  {name:<26s} max R-hat {rhat:.3f}   divergences {n_div}")
    out = {k: np.asarray(v) for k, v in mcmc.get_samples().items()}
    out["n_divergent"] = np.asarray(n_div)   # kept with the draws for the diagnostics table of the report
    return out


def fit_all(d, cache=CACHE_PATH, refit=False, seed=0):
    """Posterior draws of every model, keyed by fit name. Loaded from `cache` unless `refit` is set."""
    if cache.exists() and not refit:
        z = np.load(cache)
        fits = {}
        for key in z.files:
            fit, site = key.split("/", 1)
            fits.setdefault(fit, {})[site] = z[key]
        print(f"Loaded posterior samples from {cache.relative_to(REPO)} (use --refit to sample again)")
        return fits

    ci = jnp.asarray(d.idx)
    a = lambda x: jnp.asarray(x)  # noqa: E731
    print(f"Sampling all models (NUTS, {N_CHAINS} chains x {NUM_SAMPLES} draws):")
    fits = {
        "distance_gauss_pooled": _run("distance Gaussian pooled", distance_pooled, seed + 1, a(d.plx), a(d.plx_err), ci, d.n),
        "distance_gauss_unpooled": _run("distance Gaussian unpooled", distance_unpooled, seed + 2, a(d.plx), a(d.plx_err), ci, d.n),
        "distance_t_pooled": _run("distance Student-t pooled", distance_pooled, seed + 3, a(d.plx), a(d.plx_err), ci, d.n, student_t=True),
        "distance_t_unpooled": _run("distance Student-t unpooled", distance_unpooled, seed + 4, a(d.plx), a(d.plx_err), ci, d.n, student_t=True),
        "rv_pooled": _run("radial velocity pooled", rv_pooled, seed + 5, a(d.rv), a(d.rv_err), ci, d.n),
        "rv_unpooled": _run("radial velocity unpooled", rv_unpooled, seed + 6, a(d.rv), a(d.rv_err), ci, d.n),
        "met_pooled": _run("metallicity pooled", met_pooled, seed + 7, a(d.mh), a(d.mh_err), ci, d.n),
    }
    fits["met_unpooled"] = met_unpooled(d, len(fits["met_pooled"]["theta"]), seed + 8)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, **{f"{fit}/{site}": v for fit, s in fits.items() for site, v in s.items()})
    return fits


# --------------------------------------------------------------------------------------------- pooling
@dataclass
class Pooling:
    """Unpooled vs pooled estimates of the pooled quantity of one model.

    `to_scale` maps the physical quantity onto the scale on which the population distribution acts
    (log10 for depths, ln for dispersions, identity for metallicities); `mu`, `tau` are the posterior-median
    population mean and spread on that scale.
    """
    unpooled: np.ndarray  # draws x clusters, physical units
    pooled: np.ndarray
    mu: float
    tau: float
    to_scale: callable
    from_scale: callable

    def band(self, k=1.0):
        """Population median and the central band mu ± k tau, in physical units."""
        return self.from_scale(self.mu - k * self.tau), self.from_scale(self.mu), self.from_scale(self.mu + k * self.tau)

    def precision_ratio(self):
        """Own uncertainty of each cluster relative to the spread between clusters, sigma_c / tau."""
        return np.std(self.to_scale(self.unpooled), axis=0) / self.tau

    def pooling_factor(self):
        """lambda_c = sigma_c^2 / (sigma_c^2 + tau^2): weight of the population mean (exact for a normal hierarchy)."""
        r = self.precision_ratio()
        return r**2 / (1 + r**2)


def pooling(fits):
    """Pooling summary of every model: distance (Gaussian and Student-t), radial velocity, metallicity."""
    def distance(kind):
        pooled = fits[f"distance_{kind}_pooled"]
        return Pooling(fits[f"distance_{kind}_unpooled"]["R_c"], pooled["R_c"], float(np.median(pooled["mu"])),
                       float(np.median(10 ** pooled["log_tau"])), np.log10, lambda x: 10**x)

    rv = fits["rv_pooled"]
    met = fits["met_pooled"]
    return {
        "distance": distance("gauss"),
        "distance_t": distance("t"),
        "rv": Pooling(fits["rv_unpooled"]["sigma_cluster"], rv["sigma_cluster"], float(np.median(rv["mu_pop"])),
                      float(np.median(rv["tau_pop"])), np.log, np.exp),
        "metallicity": Pooling(fits["met_unpooled"]["theta"], met["theta"], float(np.median(met["mu_pop"])),
                               float(np.median(met["tau_pop"])), lambda x: x, lambda x: x),
    }
