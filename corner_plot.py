import corner
import matplotlib.pyplot as plt
import numpy as np


def make_corner_plot(
    posterior_samples,
    parameter_names,
    *,
    title="Joint posterior",
    bins=30,
    color="C0",
    contour_levels=(0.68, 0.95),
    quantile_levels=(0.025, 0.16, 0.50, 0.84, 0.975),
    show_titles=True,
    title_statistic="mean",
    title_fmt=".2f",
    fill_contours=True,
    plot_datapoints=False,
    figsize=None,
    discard=0,
    thin=1,
    show=True,
    print_summary=True,
):
    """Create a corner plot and summarize posterior samples.

    Parameters
    ----------
    posterior_samples : array-like or sampler object
        Either flattened samples with shape ``(n_samples, n_parameters)``,
        a raw chain with shape ``(n_draws, n_walkers, n_parameters)``,
        or an emcee/zeus sampler exposing ``get_chain``.
    parameter_names : sequence of str
        Labels corresponding to the columns of ``posterior_samples``.
    discard : int, optional
        Number of initial draws to discard for array-like chains. For sampler
        objects this is passed to ``get_chain``.
    thin : int, optional
        Keep every ``thin``-th draw. For sampler objects this is passed to
        ``get_chain``.
    """
    if discard < 0 or thin < 1:
        raise ValueError("discard must be non-negative and thin must be positive.")

    from_sampler = hasattr(posterior_samples, "get_chain")

    if from_sampler:
        samples = posterior_samples.get_chain(
            discard=discard,
            thin=thin,
        )
    else:
        samples = np.asarray(posterior_samples, dtype=float)

    samples = np.asarray(samples, dtype=float)

    if samples.ndim == 3:
        if not from_sampler:
            samples = samples[discard::thin]
        samples = samples.reshape(-1, samples.shape[-1])
    elif samples.ndim == 2:
        if not from_sampler:
            samples = samples[discard::thin]
    else:
        raise ValueError(
            "Samples must be 2D, 3D, or a sampler with get_chain()."
        )

    if samples.ndim != 2:
        raise ValueError(
            "posterior_samples must have shape "
            "(n_samples, n_parameters)."
        )

    n_samples, n_parameters = samples.shape

    if n_samples < 2:
        raise ValueError("At least two posterior samples are required.")

    parameter_names = list(parameter_names)

    if len(parameter_names) != n_parameters:
        raise ValueError(
            "The number of parameter names must match the "
            "number of sample columns."
        )

    if not np.all(np.isfinite(samples)):
        raise ValueError("posterior_samples contains non-finite values.")

    contour_levels = np.asarray(contour_levels, dtype=float)
    quantile_levels = np.asarray(quantile_levels, dtype=float)

    if np.any((contour_levels <= 0) | (contour_levels >= 1)):
        raise ValueError("contour_levels must lie between 0 and 1.")

    if np.any(np.diff(contour_levels) <= 0):
        raise ValueError("contour_levels must be increasing.")

    if np.any((quantile_levels < 0) | (quantile_levels > 1)):
        raise ValueError("quantile_levels must lie between 0 and 1.")

    if np.any(np.diff(quantile_levels) <= 0):
        raise ValueError("quantile_levels must be increasing.")

    if title_statistic not in {"mean", None}:
        raise ValueError("title_statistic must be 'mean' or None.")

    quantiles = np.quantile(
        samples,
        quantile_levels,
        axis=0,
    )
    means = np.mean(samples, axis=0)
    standard_deviations = np.std(samples, axis=0, ddof=1)

    if figsize is None:
        figsize = (2.5 * n_parameters, 2.5 * n_parameters)

    figure = plt.figure(figsize=figsize)

    figure = corner.corner(
        samples,
        labels=list(parameter_names),
        bins=bins,
        color=color,
        levels=contour_levels,
        quantiles=quantile_levels,
        show_titles=False,
        title_fmt=title_fmt,
        fill_contours=fill_contours,
        plot_datapoints=plot_datapoints,
        fig=figure,
    )

    if title is not None:
        figure.suptitle(title, y=1.02)

    if show_titles:
        axes = np.asarray(figure.axes).reshape(
            n_parameters,
            n_parameters,
        )

        for index, name in enumerate(parameter_names):
            if title_statistic == "mean":
                if title_fmt is None:
                    mean_text = f"{means[index]:.3g}"
                    sd_text = f"{standard_deviations[index]:.3g}"
                else:
                    mean_text = format(means[index], title_fmt)
                    sd_text = format(standard_deviations[index], title_fmt)

                title = (
                    f"{name}\n"
                    f"{mean_text} ± {sd_text}"
                )
            else:
                title = str(name)

            axes[index, index].set_title(title)

    summary = {
        "figure": figure,
        "samples": samples,
        "parameter_names": parameter_names,
        "quantile_levels": quantile_levels,
        "quantiles": quantiles,
        "means": means,
        "standard_deviations": standard_deviations,
    }

    if print_summary:
        print("Posterior estimates (mean ± standard deviation):")
        for name, mean, sd in zip(
            parameter_names,
            means,
            standard_deviations,
        ):
            print(f"{name}: {mean:.3f} ± {sd:.3f}")

    if show:
        plt.show()

    return summary
