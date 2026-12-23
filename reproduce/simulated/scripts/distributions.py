import contextlib
import io
import math

import matplotlib.pyplot as plt
import numpy as np
from common import PLOT_STYLE
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator
from pipeline import (
    MIN_TARGETS,
    PRIOR_TOTAL_MU,
    PRIOR_TOTAL_SIGMA,
    append_control_cells,
    sample_edge_effect_factors,
)
from scipy import stats
from simulated_data_generator import (
    generate_gene_expression,
    generate_ground_truth,
    generate_prior,
)

BLUES = ("#86bbf0", "#4690dd", "#1d62b8", "#143c7d")
DEFAULT_COLOR = "#e8590c"
BAR_COLOR = "#2f74c0"
NEUTRAL = "#c3cbd4"
INK = "#1f2933"
MUTED = "#52606d"
AXIS = "#9aa5b1"
NOTE_SIZE = 7.5

STYLE = PLOT_STYLE | {
    "axes.titlelocation": "left",
    "axes.titlesize": 10,
    "axes.titlepad": 10,
    "axes.titlecolor": INK,
    "axes.labelsize": 9,
    "axes.labelpad": 6,
    "axes.labelcolor": INK,
    "axes.edgecolor": AXIS,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.spines.left": False,
    "axes.grid.axis": "y",
    "grid.color": "#e6eaee",
    "grid.linewidth": 0.8,
    "grid.alpha": 1,
    "xtick.color": AXIS,
    "xtick.labelcolor": MUTED,
    "xtick.major.size": 3,
    "ytick.labelcolor": MUTED,
    "ytick.major.size": 0,
    "ytick.major.pad": 5,
    "legend.frameon": True,
    "legend.fontsize": 8,
    "legend.labelcolor": INK,
    "legend.labelspacing": 0.55,
    "legend.facecolor": "white",
    "legend.edgecolor": "none",
    "legend.framealpha": 1,
    "figure.constrained_layout.use": True,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.05,
}

TARGETS_REACH = 200
TARGETS_BIN = 5
PROPENSITY_REACH = 5
PROPENSITY_TOP = 1.6
GAMMA_PROPENSITY = 1
GAMMA_REACH = 3
EFFECT_REACH = 1.5
LIBRARY_REACH = 40


@contextlib.contextmanager
def figure(output_file, *panels, width=5.0, sharey=False):
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(
            1, len(panels), figsize=(width, 3.8), sharey=sharey, squeeze=False
        )
        for ax, (title, xlabel, ylabel) in zip(axes[0], panels):
            ax.set_title(title)
            ax.set_xlabel(xlabel, labelpad=5)
            ax.set_ylabel(ylabel)
            ax.xaxis.set_major_locator(MaxNLocator(nbins=8, steps=[1, 2, 5, 10]))
            ax.yaxis.set_major_locator(MaxNLocator(nbins=7, steps=[1, 2, 5, 10]))
        yield axes[0]
        output_file.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_file)
        plt.close(fig)


def guide(ax, x, label):
    ax.axvline(x, color=MUTED, linewidth=0.9, linestyle=(0, (1.5, 2)), zorder=2)
    ax.annotate(
        label,
        xy=(x, 1),
        xycoords=("data", "axes fraction"),
        xytext=(3, -2),
        textcoords="offset points",
        va="top",
        fontsize=NOTE_SIZE,
        color=MUTED,
    )


def plot_sweep(ax, x, values, default, curve, label, density=True):
    curves = [curve(value) for value in values]
    if density:
        floor = 0.002 * max(y.max() for y in curves)
        curves = [np.where(y < floor, np.nan, y) for y in curves]

    ramp = LinearSegmentedColormap.from_list("blues", BLUES)
    blues = iter(ramp(np.linspace(0, 1, len(values) - 1)))
    for value, y in zip(values, curves):
        line = {"linewidth": 1.8, "solid_capstyle": "round"}
        if math.isclose(value, default):
            name = f"{label(value)} (default)"
            ax.plot(x, y, color=DEFAULT_COLOR, label=name, zorder=4, **line)
        else:
            ax.plot(x, y, color=next(blues), label=label(value), zorder=3, **line)
    ax.legend(loc="upper right", handlelength=1.6, handletextpad=0.7, borderaxespad=0)


def sigma_label(sigma):
    return f"σ = {sigma:g}"


def pair_title(parameter, fixed, equation):
    return (
        f"Effect of {parameter} on the log-normal distribution\n"
        f"at {fixed} (Eq. {equation})"
    )


def lognormal_density(x, median, sigma):
    return stats.lognorm.pdf(x, s=sigma, scale=median)


def linear_grid(high):
    return np.union1d(np.geomspace(high * 1e-5, high, 1000), np.linspace(0, high, 1001))


def make_prior(params, seed):
    return generate_prior(
        n_genes=params["n_genes"],
        n_tfs=params["n_tfs"],
        total_mu=PRIOR_TOTAL_MU,
        total_sigma=PRIOR_TOTAL_SIGMA,
        up_probability=params["up_probability"],
        random_seed=seed,
    )


def plot_target_counts(seeds, params, output_file):
    counts = np.concatenate(
        [make_prior(params, seed)["source"].value_counts() for seed in seeds]
    )
    beyond = (counts >= TARGETS_REACH).mean()
    edges = np.arange(0, TARGETS_REACH + TARGETS_BIN, TARGETS_BIN)
    binned, _ = np.histogram(counts[counts < TARGETS_REACH], bins=edges)

    title = (
        f"Log-normal distribution at μ = {PRIOR_TOTAL_MU:g},"
        f" σ = {PRIOR_TOTAL_SIGMA:g} (Eq. 15)"
    )
    with figure(output_file, (title, "Targets per TF", "Number of TFs")) as (ax,):
        ax.bar(
            edges[:-1],
            binned / len(seeds),
            width=TARGETS_BIN,
            align="edge",
            color=np.where(edges[:-1] >= MIN_TARGETS, BAR_COLOR, NEUTRAL),
            edgecolor="white",
            linewidth=0.6,
        )
        ax.set_xlim(0, TARGETS_REACH)
        guide(ax, MIN_TARGETS, f"cut-off {MIN_TARGETS}")
        ax.legend(
            handles=[
                Patch(color=BAR_COLOR, label=f"scored (≥ {MIN_TARGETS} targets)"),
                Patch(color=NEUTRAL, label="not scored"),
            ],
            loc="upper right",
            handlelength=1,
            handleheight=1,
        )
        ax.text(
            0.985,
            0.1,
            f"{beyond:.1%} of TFs have {TARGETS_REACH} or more"
            f" targets (max {counts.max()}) →",
            transform=ax.transAxes,
            ha="right",
            fontsize=NOTE_SIZE,
            color=MUTED,
        )


def plot_gene_propensity(sigmas, default, output_file):
    panel = (
        "Effect of σ on the log-normal distribution at μ = 0 (Eq. 17)",
        "Gene propensity g",
        "Probability density",
    )
    x = linear_grid(PROPENSITY_REACH)
    with figure(output_file, panel) as (ax,):
        plot_sweep(
            ax,
            x,
            sigmas,
            default,
            lambda s: lognormal_density(x, 1, s),
            sigma_label,
            density=False,
        )
        ax.set_xlim(0, PROPENSITY_REACH)
        ax.set_ylim(0, PROPENSITY_TOP)


def plot_gamma_shape(alphas, default, output_file):
    panel = (
        "Effect of α on the gamma distribution at θ = $g_j$ / α (Eq. 18)",
        "Gene value v",
        "Probability density",
    )
    x = np.linspace(0, GAMMA_REACH, 600)
    with figure(output_file, panel) as (ax,):
        plot_sweep(
            ax,
            x,
            alphas,
            default,
            lambda a: stats.gamma.pdf(x, a=a, scale=GAMMA_PROPENSITY / a),
            lambda a: f"α = {a:g}",
        )
        ax.set_xlim(0, GAMMA_REACH)
        ax.set_ylim(0, ax.get_ylim()[1] * 1.1)


def plot_edge_effect(mus, default_mu, sigmas, default_sigma, output_file):

    def mu_label(mu):
        return f"μ = log {math.exp(mu):.3g}"

    xlabel = "Edge effect factor f"
    panels = (
        (
            pair_title("μ", sigma_label(default_sigma), 19),
            xlabel,
            "Probability density",
        ),
        (pair_title("σ", mu_label(default_mu), 19), xlabel, ""),
    )
    x = linear_grid(EFFECT_REACH)
    with figure(output_file, *panels, width=8.0, sharey=True) as (left, right):
        plot_sweep(
            left,
            x,
            mus,
            default_mu,
            lambda mu: lognormal_density(x, math.exp(mu), default_sigma),
            mu_label,
        )
        plot_sweep(
            right,
            x,
            sigmas,
            default_sigma,
            lambda s: lognormal_density(x, math.exp(default_mu), s),
            sigma_label,
        )
        for ax in (left, right):
            ax.set_xlim(0, EFFECT_REACH)
        left.set_ylim(bottom=0)


def plot_library_size(sizes, default_size, sigmas, default_sigma, output_file):

    def power(size):
        exponent = str(round(math.log10(size)))
        return "10" + exponent.translate(str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹"))

    def mu_label(size):
        return f"μ = log {power(size)}"

    panels = (
        (
            pair_title("μ", sigma_label(default_sigma), 21),
            "Library size S (log scale)",
            "Probability density",
        ),
        (
            pair_title("σ", mu_label(default_size), 21),
            "Library size S (thousands of counts)",
            "Probability density",
        ),
    )
    ticks = np.logspace(1, 7, 7)
    x_log = np.geomspace(ticks[0], ticks[-1], 1500)
    x = linear_grid(LIBRARY_REACH)
    with figure(output_file, *panels, width=8.0) as (left, right):
        plot_sweep(
            left,
            x_log,
            sizes,
            default_size,
            lambda m: lognormal_density(x_log, m, default_sigma) * x_log * np.log(10),
            mu_label,
        )
        left.set_xscale("log")
        left.set_xlim(ticks[0], ticks[-1])
        left.set_xticks(ticks, [power(tick) for tick in ticks])
        left.minorticks_off()
        left.set_ylim(0, left.get_ylim()[1] * 1.5)

        plot_sweep(
            right,
            x,
            sigmas,
            default_sigma,
            lambda s: lognormal_density(x, default_size / 1000, s),
            sigma_label,
        )
        right.set_xlim(0, LIBRARY_REACH)
        right.set_ylim(bottom=0)


def zero_percentages(params, seed, mask_values):
    prior = make_prior(params, seed)
    prior["weight"] = sample_edge_effect_factors(
        prior,
        log_mu=params["tf_effect_log_mu"],
        log_sigma=params["tf_effect_log_sigma"],
        random_seed=seed,
    )
    truth = generate_ground_truth(
        n_cells=params["n_cells"],
        n_tfs=params["n_tfs"],
        ground_truth_active_inactive_prob=params["ground_truth_active_inactive_prob"],
        random_seed=seed,
    )
    truth = append_control_cells(truth, params["n_control_cells"])

    percentages = []
    for mask_probability in mask_values:
        with contextlib.redirect_stdout(io.StringIO()):
            expression = generate_gene_expression(
                n_cells=len(truth),
                n_genes=params["n_genes"],
                tf_effect_factor=1.0,
                target_libsize=params["target_libsize"],
                random_seed=seed,
                gene_propensity_sigma=params["gene_propensity_sigma"],
                prior_dfs=prior,
                ground_truth_dfs=truth,
                gamma_shape_parameter=params["gamma_shape_parameter"],
                library_log_sd=params["library_log_sd"],
                mask_probability=mask_probability,
            )
        percentages.append((expression.to_numpy() == 0).mean() * 100)
    return percentages


def plot_dropout(seeds, params, mask_values, default, output_file):
    levels = sorted({0.0, *mask_values})
    zeros = np.array([zero_percentages(params, seed, levels) for seed in seeds])
    replicates = dict(zip(levels, zeros.T))
    poisson = replicates[0.0].mean()
    totals = np.array([replicates[p].mean() for p in mask_values])
    x = np.arange(len(mask_values))
    jitter = np.random.default_rng(0).uniform(-0.15, 0.15, len(seeds))

    panel = (
        "Effect of dropout probability on the share of zeros",
        "Dropout probability",
        "Zeros (%)",
    )
    with figure(output_file, panel) as (ax,):
        bar = {"width": 0.5, "edgecolor": "white", "linewidth": 1.2, "zorder": 3}
        ax.bar(x, poisson, color=NEUTRAL, **bar)
        ax.bar(
            x,
            totals - poisson,
            bottom=poisson,
            color=BAR_COLOR,
            **bar,
        )
        for xi, p, total in zip(x, mask_values, totals):
            dots = replicates[p]
            points = ax.scatter(
                xi + jitter,
                dots,
                s=7,
                color=INK,
                alpha=0.45,
                linewidths=0,
                label=f"replicates (n = {len(seeds)})",
                zorder=3.5,
            )
            ax.annotate(
                f"{total:.0f}%",
                xy=(xi, dots.max()),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                color=INK,
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.2},
                zorder=2.5,
            )
        ax.set_xticks(
            x,
            [f"{p:g}" + " (default)" * math.isclose(p, default) for p in mask_values],
        )
        ax.tick_params(axis="x", length=0, pad=5)
        ax.set_xlim(-0.5, len(x) - 0.5)
        ax.set_yticks(range(0, 101, 25))
        ax.set_ylim(0, 115)
        ax.spines["bottom"].set_zorder(4)
        ax.legend(
            handles=[
                Patch(color=BAR_COLOR, label="added by dropout"),
                Patch(color=NEUTRAL, label="Poisson zeros"),
                points,
            ],
            loc="upper left",
            ncols=3,
            scatterpoints=1,
            columnspacing=1.8,
            handlelength=1,
            handleheight=1,
            borderaxespad=0,
        )
