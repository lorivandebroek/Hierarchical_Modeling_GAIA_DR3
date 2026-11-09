import arviz as az
import numpy as np
import matplotlib.pyplot as plt


def make_inference_data(raw_chain, parameter_names):
    """
    raw_chain shape:
        (draws, walkers, parameters)

    ArviZ expects:
        (chains, draws, parameters)
    """
    raw_chain = np.asarray(raw_chain)

    n_draws, n_walkers, n_parameters = raw_chain.shape
    assert len(parameter_names) == n_parameters

    posterior = {
        name: raw_chain[:, :, i].T
        for i, name in enumerate(parameter_names)
    }

    # This nested-dictionary form matches the ArviZ version
    # installed in the BDA environment.
    return az.from_dict({"posterior": posterior})


def _as_dataset(arviz_result):
    """Return the xarray Dataset contained in an ArviZ result."""
    if hasattr(arviz_result, "ds"):
        return arviz_result.ds

    return arviz_result






def analyze_mcmc_chain(
    sampler,
    parameter_names,
    burn_in,
    thin,
):
    # ---------------------------------------------------------------
    # 1. Retrieve the raw, unflattened chain
    # ---------------------------------------------------------------
    # Shape: (draws, walkers, parameters)
    raw_chain = np.asarray(sampler.get_chain())

    n_draws, n_walkers, n_parameters = raw_chain.shape

    print("Raw chain shape:", raw_chain.shape)

    # ---------------------------------------------------------------
    # 2. Inspect the raw traces before removing burn-in
    # ---------------------------------------------------------------
    idata_raw = make_inference_data(raw_chain, parameter_names)

    az.plot_trace(idata_raw, var_names=parameter_names)
    plt.suptitle("Raw traces", y=1.02)
    plt.tight_layout()
    plt.show()

    # ---------------------------------------------------------------
    # 3. Remove a provisional burn-in region
    # ---------------------------------------------------------------
    # Burn-in is removed along the draw/step axis,
    # separately for every walker.
    post_burn_chain = raw_chain[burn_in:]

    print("Post-burn-in chain shape:", post_burn_chain.shape)
    print(
        "Discarded walker states:",
        burn_in * n_walkers,
    )

    idata_post_burn = make_inference_data(
        post_burn_chain,
        parameter_names,
    )

    # ---------------------------------------------------------------
    # 4. Inspect traces after burn-in
    # ---------------------------------------------------------------
    az.plot_trace(idata_post_burn, var_names=parameter_names)
    plt.suptitle("Post-burn-in traces", y=1.02)
    plt.tight_layout()
    plt.show()

    # ---------------------------------------------------------------
    # 5. Inspect autocorrelation
    # ---------------------------------------------------------------
    az.plot_autocorr(
        idata_post_burn,
        var_names=parameter_names,
        max_lag=100,
    )
    plt.tight_layout()
    plt.show()

    # ---------------------------------------------------------------
    # 6. Compute ESS, R-hat, and summary statistics
    # ---------------------------------------------------------------
    summary = az.summary(
        idata_post_burn,
        var_names=parameter_names,
        kind="all",
        ci_kind="hdi", 
        ci_prob=0.90,
    )

    print(summary)

    # Effective sample size
    ess_bulk = _as_dataset(
        az.ess(
            idata_post_burn,
            var_names=parameter_names,
            method="bulk",
        )
    )

    # R-hat convergence diagnostic
    rhat = _as_dataset(
        az.rhat(
            idata_post_burn,
            var_names=parameter_names,
        )
    )

    print("\nBulk ESS:")
    print(ess_bulk)

    print("\nR-hat:")
    print(rhat)

    # This is an ESS-equivalent autocorrelation time:
    #
    # tau_equivalent ≈ total number of post-burn-in states / ESS
    #
    # It is useful as a compact estimate, but it is not exactly
    # the same estimator as emcee.get_autocorr_time().
    total_post_burn_states = (
        post_burn_chain.shape[0] * post_burn_chain.shape[1]
    )

    ess_values = np.asarray(
        ess_bulk.to_array()
    ).reshape(-1)

    tau_equivalent = total_post_burn_states / ess_values

    print("\nESS-equivalent autocorrelation times:")
    for name, tau in zip(parameter_names, tau_equivalent):
        print(f"{name}: {tau:.2f}")

    # ---------------------------------------------------------------
    # 7. Thin only after inspecting the diagnostics
    # ---------------------------------------------------------------
    # Thinning is optional. It reduces storage and visible correlation,
    # but does not create additional information.
    thinned_chain = post_burn_chain[::thin]

    idata_thinned = make_inference_data(
        thinned_chain,
        parameter_names,
    )

    # Compute summaries from the thinned ArviZ object while its
    # chain and draw dimensions are still preserved.
    summary_thinned = az.summary(
        idata_thinned,
        var_names=parameter_names,
        kind="all",
        ci_kind="hdi",
        ci_prob=0.90,
    )

    print("\nSummary of thinned chain:")
    print(summary_thinned)

    print("\nThinned chain shape:", thinned_chain.shape)
    print(
        "Retained samples after flattening:",
        thinned_chain.shape[0] * thinned_chain.shape[1],
    )

    # ---------------------------------------------------------------
    # 8. Extract a flattened posterior sample if needed
    # ---------------------------------------------------------------
    # This happens only after all chain diagnostics.
    flattened_dataset = az.extract(
        idata_thinned,
        combined=True,
    )

    # Convert the extracted xarray Dataset into a NumPy array.
    # Rows are posterior samples; columns follow parameter_names.
    flattened_samples = np.column_stack(
        [flattened_dataset[name].values for name in parameter_names]
    )

    print("Flattened NumPy array shape:", flattened_samples.shape)

    return {
        "raw_chain": raw_chain,
        "idata_raw": idata_raw,
        "idata_post_burn": idata_post_burn,
        "idata_thinned": idata_thinned,
        "summary": summary,
        "summary_thinned": summary_thinned,
        "ess_bulk": ess_bulk,
        "rhat": rhat,
        "tau_equivalent": tau_equivalent,
        "flattened_samples": flattened_samples,
    }
