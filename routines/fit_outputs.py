"""
Outputs written at the end of a nested-sampling fit (03, 05, 06): diagnostic
plots, prior vs posterior histograms, parameter table and samples, and corner
plot. All files are written to ``filepath_save``.
"""

import corner
from dynesty import plotting as dyplot
from matplotlib import pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
from tqdm import trange


def plot_diagnostics(results, labels, filepath_save):
    """Print the run summary and save the run plot and trace plot.

    Writes RUNPLOT.png and TRACEPLOT.png.
    """
    results.summary()

    fig, axes = dyplot.runplot(results)
    fig.savefig(filepath_save + "RUNPLOT.png")

    fig, axes = dyplot.traceplot(results, truth_color='black', show_titles=True, trace_cmap='viridis', connect=True, connect_highlight=range(10), labels=labels)
    fig.savefig(filepath_save + "TRACEPLOT.png")


def plot_prior_vs_posterior(samples, priors_print, labels, filepath_save, nbins=100, seed=None):
    """Histogram of the prior and the posterior of each parameter, one page each.

    The prior is sampled with ``priors_print`` (as many draws as samples),
    with random seed ``seed`` (None: not reproducible).
    Writes SAMPLES_COMP.pdf.
    """
    len_samples = len(samples)
    rng = np.random.default_rng(seed)
    prior_samples = np.zeros((len_samples, len(priors_print)))
    for i in range(len(priors_print)):
        prior_samples[:, i] = priors_print[i].rvs(len_samples, random_state=rng)

    fig_name = filepath_save + "SAMPLES_COMP.pdf"
    with PdfPages(fig_name) as pdf:
        for i in trange(len(labels)):
            plt.rc('xtick', labelsize=20)
            plt.rc('ytick', labelsize=15)
            plt.figure(figsize=(15, 7))
            plt.xlabel(labels[i], fontsize=30, color='black')
            plt.ylabel('N Samples', fontsize=20, color='black')

            bins_s = np.linspace(min(prior_samples[:, i]),max( prior_samples[:, i]),nbins)

            hist, bins_i = np.histogram(prior_samples[:, i], bins=bins_s)
            bins = 0.5 * (bins_i[:-1] + bins_i[1:])
            width = bins[1] - bins[0]
            data = hist / sum(hist)
            plt.bar(bins, data, color="red", alpha=0.3, width=width, align='center', label="Prior")
            plt.xlim(min(bins), max(bins))

            hist, bins_i = np.histogram(samples[:, i], bins=bins_s)
            bins = 0.5 * (bins_i[:-1] + bins_i[1:])
            width = bins[1] - bins[0]
            data = hist / sum(hist)
            plt.bar(bins, data, color="green", alpha=0.5, width=width, align='center', label="Posterior")
            plt.axvline(np.median(samples[:, i]), color='blue')

            plt.legend(loc=0, fontsize=10)
            pdf.savefig(bbox_inches='tight')
            plt.close("all")


def save_params_and_samples(samples, logz, logzerr, filepath_save):
    """Save the posterior samples and the parameter table.

    PARAMS.dat: one row per parameter (median, upper error, lower error, from
    the 16th, 50th and 84th percentiles); the last row is logz, logzerr, logzerr.
    SAMPLES.dat: the equally-weighted samples.
    Returns the medians of the parameters.
    """
    real = list(map(lambda v: (v[1], v[2] - v[1], v[1] - v[0]), zip(*np.percentile(samples, [16, 50, 84], axis=0))))
    params = np.zeros(len(real))
    for i in range(len(real)):
        params[i] = real[i][0]

    real.append([logz, logzerr, logzerr])

    np.savetxt(filepath_save + "SAMPLES.dat", samples, fmt='%10.8f')
    np.savetxt(filepath_save + "PARAMS.dat", real, fmt='%10.8f')
    return params


def plot_corner(samples, labels, filepath_save):
    """Corner plot of the samples, with the medians marked.

    Writes SAMPLES.pdf and SAMPLES.png.
    """
    params = np.percentile(samples, 50, axis=0)
    fig = corner.corner(samples, labels=labels,
                        plot_density=True,
                        title_fmt=".3f",
                        truths=params,
                        quantiles=[0.16, 0.5, 0.84],
                        show_titles=True,
                        label_kwargs={'fontsize': 14},
                        title_kwargs={"fontsize": 10},
                        color="cornflowerblue",
                        truth_color="darkorange",
                        fill_contours=True,
                        smooth1d=1.0,
                        smooth=1.0,
                        plot_datapoints=0)
    fig.savefig(filepath_save + "SAMPLES.pdf")
    fig.savefig(filepath_save + "SAMPLES.png")
    plt.close("all")
