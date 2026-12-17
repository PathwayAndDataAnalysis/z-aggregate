import math

import matplotlib.pyplot as plt
import numpy as np
from common import AUCELL_METHODS, DIRECTIONS, METHODS, PLOT_STYLE
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Patch
from matplotlib.ticker import NullLocator

TASKS = [(task, title) for _, task, title in reversed(DIRECTIONS)]
FIGURE_TITLE_SIZE = 11
DIRECTION_LABEL_SIZE = 10


def label_direction(ax, title):
    ax.annotate(
        title,
        xy=(0.5, 0),
        xycoords=ax.xaxis.label,
        xytext=(0, -5),
        textcoords="offset points",
        ha="center",
        va="top",
        fontsize=DIRECTION_LABEL_SIZE,
    )


COUNT_PANELS = (
    ("MWU_Significant", "TFs recovered (MWU, BH ≤ 0.1)"),
    (
        "Best_Count_DeLong_Significant",
        "TFs where method is significantly best (DeLong, BH ≤ 0.1)",
    ),
)

BAR_HEIGHT = 0.62
PAIRWISE_BAR_HEIGHT = 0.675
PANEL_INCHES = 2.2
BAR_RADIUS_POINTS = 2.0
DOT_SIZE = 12
KEY_COLOR = "0.45"


def draw_dots(ax, values, y, mean, color, rng):
    values = np.asarray(values, dtype=float)
    on_bar = (values != 0) & (np.abs(values) <= abs(mean))
    offsets = y + rng.uniform(-0.18, 0.18, len(values))
    ax.scatter(
        values[on_bar],
        offsets[on_bar],
        s=DOT_SIZE,
        facecolor="white",
        edgecolor=color,
        linewidth=0.6,
        zorder=3,
    )
    ax.scatter(
        values[~on_bar],
        offsets[~on_bar],
        s=DOT_SIZE,
        facecolor=color,
        edgecolor="white",
        linewidth=0.5,
        zorder=3,
    )


def match_panel_height(fig, ax, inches=PANEL_INCHES):
    for _ in range(3):
        fig.draw_without_rendering()
        height = ax.get_position().height * fig.get_figheight()
        fig.set_figheight(fig.get_figheight() + inches - height)
    fig.draw_without_rendering()


def round_bar_ends(ax, bars, side, radius_points=BAR_RADIUS_POINTS):
    radius = radius_points * ax.figure.dpi / 72
    for bar in bars:
        transform = bar.get_data_transform()
        (x0, y0), (x1, y1) = transform.transform(bar.get_bbox().get_points())
        left, right = min(x0, x1), max(x0, x1)
        bottom, top = min(y0, y1), max(y0, y1)
        length = right - left
        if length == 0:
            continue
        size = min(radius, (top - bottom) / 2, length)
        if side == "right":
            left -= 3 * size
        else:
            right += 3 * size
        box = FancyBboxPatch(
            (left, bottom),
            right - left,
            top - bottom,
            boxstyle=f"round,pad=0,rounding_size={size}",
        )
        bar.set_clip_path(box.get_path().transformed(transform.inverted()), transform)


def add_key(fig, n_seeds):
    dot = {"linestyle": "none", "marker": "o", "markersize": 4.5}
    key = [
        Patch(
            facecolor=KEY_COLOR, label=f"Bar: average over {n_seeds} simulated datasets"
        ),
        (
            Line2D([], [], markerfacecolor="white", markeredgecolor=KEY_COLOR, **dot),
            Line2D([], [], markerfacecolor=KEY_COLOR, markeredgecolor="white", **dot),
        ),
    ]
    fig.legend(
        handles=key,
        labels=[key[0].get_label(), "Dot: one simulated dataset (white on bar)"],
        handler_map={tuple: HandlerTuple(ndivide=None, pad=0.6)},
        loc="outside lower center",
        ncols=len(key),
        frameon=False,
        fontsize=8,
        columnspacing=2.0,
    )


def order_by_count(table, column):
    other = next(name for name, _ in COUNT_PANELS if name != column)
    means = table.groupby("Method")[[column, other]].mean()
    methods = [method for method in METHODS if method in means.index]
    return sorted(
        methods,
        key=lambda m: (-means.at[m, column], -means.at[m, other], methods.index(m)),
    )


def plot_counts(by_seed, output_file):
    rng = np.random.default_rng(0)
    n_seeds = by_seed["Seed"].nunique()
    bars = []

    with plt.rc_context(PLOT_STYLE):
        fig, axes = plt.subplots(
            2, 2, figsize=(8, 6.0), sharex="row", constrained_layout=True
        )
        for row, (column, xlabel) in enumerate(COUNT_PANELS):
            row_max = by_seed.loc[by_seed["Direction"].isin(dict(TASKS)), column].max()
            axes[row, 0].set_xlim(0, max(row_max, 1) * 1.12)
            for col, (task, title) in enumerate(TASKS):
                ax = axes[row, col]
                table = by_seed.loc[by_seed["Direction"].eq(task)]
                methods = order_by_count(table, column)
                for y, method in enumerate(methods):
                    values = table.loc[table["Method"].eq(method), column]
                    color = METHODS[method]["color"]
                    mean = values.mean()
                    bars.append(
                        (ax, ax.barh(y, mean, height=BAR_HEIGHT, color=color)[0])
                    )
                    draw_dots(ax, values, y, mean, color, rng)
                    ax.text(
                        mean,
                        y - 0.36,
                        f" {mean:.1f}",
                        fontsize=7,
                        color="0.3",
                        va="center",
                    )
                ax.set_yticks(
                    range(len(methods)), [METHODS[m]["label"] for m in methods]
                )
                ax.invert_yaxis()
                ax.tick_params(axis="x", labelbottom=True)
                ax.set_xlabel(xlabel, fontsize=8)
                ax.grid(axis="y", visible=False)
                ax.spines[["top", "right"]].set_visible(False)
                if row == len(COUNT_PANELS) - 1:
                    label_direction(ax, title)

        fig.suptitle(
            "Per-TF recovery in default parameter setting",
            x=0.01,
            ha="left",
            fontsize=FIGURE_TITLE_SIZE,
        )
        add_key(fig, n_seeds)
        match_panel_height(fig, fig.axes[0])
        for ax, bar in bars:
            round_bar_ends(ax, [bar], "right")
        output_file.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_file, dpi=300, bbox_inches="tight")
        plt.close(fig)
    print(f"Saved: {output_file}")


def plot_pairwise(by_seed, output_file):
    rng = np.random.default_rng(0)
    n_seeds = by_seed["Seed"].nunique()
    reference = by_seed["Reference"].iloc[0]
    green = METHODS[reference]["color"]
    methods = [m for m in METHODS if m != reference and m in set(by_seed["Method"])]
    tasks = [
        (task, title) for task, title in TASKS if task in set(by_seed["Direction"])
    ]
    reach = max(by_seed[["Reference_Better", "Compared_Better"]].to_numpy().max(), 1)
    reach *= 1.18
    rounded = []

    with plt.rc_context(PLOT_STYLE):
        fig, axes = plt.subplots(
            1,
            len(tasks),
            figsize=(4 * len(tasks), PANEL_INCHES + 1.26),
            sharex=True,
            sharey=True,
            constrained_layout=True,
            squeeze=False,
        )
        for ax, (task, title) in zip(axes[0], tasks):
            table = by_seed.loc[by_seed["Direction"].eq(task)]
            for y, method in enumerate(methods):
                rows = table.loc[table["Method"].eq(method)]
                for column, sign, color in (
                    ("Reference_Better", 1, green),
                    ("Compared_Better", -1, METHODS[method]["color"]),
                ):
                    values = sign * rows[column].to_numpy(dtype=float)
                    mean = values.mean()
                    bar = ax.barh(y, mean, height=PAIRWISE_BAR_HEIGHT, color=color)[0]
                    rounded.append((ax, bar, "right" if sign > 0 else "left"))
                    draw_dots(ax, values[values != 0], y, mean, color, rng)
                    ax.text(
                        mean,
                        y - 0.4,
                        f" {abs(mean):.1f} ",
                        fontsize=7,
                        color="0.3",
                        va="center",
                        ha="left" if sign > 0 else "right",
                    )
            ax.axvline(0, color="0.25", linewidth=0.8, zorder=2)
            ax.set_xlim(-reach, reach)
            ax.set_yticks(
                range(len(methods)), [f"vs {METHODS[m]['label']}" for m in methods]
            )
            ax.set_ylim(len(methods) - 0.5, -0.7)
            ax.xaxis.set_major_formatter(lambda value, _: f"{abs(value):.0f}")
            ax.set_xlabel("TFs significantly better (DeLong, BH ≤ 0.1)", fontsize=8)
            ax.grid(axis="y", visible=False)
            ax.spines[["top", "right"]].set_visible(False)
            ax.text(0.01, 1.01, "← other better", transform=ax.transAxes, fontsize=8)
            ax.text(
                0.99,
                1.01,
                f"{METHODS[reference]['label']} better →",
                transform=ax.transAxes,
                ha="right",
                fontsize=8,
                color=green,
            )
            label_direction(ax, title)

        for text, size, color, offset in (
            (
                f"{METHODS[reference]['label']} against each method",
                FIGURE_TITLE_SIZE,
                "black",
                34,
            ),
            (
                "DeLong BH ≤ 0.1; TFs where either method is MWU-significant",
                9,
                "0.3",
                17,
            ),
        ):
            axes[0, 0].annotate(
                text,
                xy=(0.01, 1),
                xycoords=("figure fraction", "axes fraction"),
                xytext=(0, offset),
                textcoords="offset points",
                fontsize=size,
                color=color,
            )
        add_key(fig, n_seeds)
        match_panel_height(fig, fig.axes[0])
        for ax, bar, side in rounded:
            round_bar_ends(ax, [bar], side)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_file, dpi=300, bbox_inches="tight")
        plt.close(fig)
    print(f"Saved: {output_file}")


MARKERS = dict(zip(METHODS, ("o", "s", "^", "D", "P", "v", "X")))
TESTED_COLOR = "#5C6671"
TESTED_DASHES = (0, (4, 3))
DEFAULT_COLOR = "#E0E6EB"
METHOD_LINE = {"markersize": 4.8, "markerfacecolor": "white", "linewidth": 1.5}

TITLES = {
    "gene_propensity_sigma": "Spread of gene propensity (σ in Eq. 17)",
    "gamma_shape_parameter": "Shape of the gamma distribution (α in Eq. 18)",
    "tf_effect_log_mu": "TF effect factor strength (μ in Eq. 19)",
    "tf_effect_log_sigma": "Spread of TF effect factor strength (σ in Eq. 19)",
    "target_libsize": "Expected library size (μ in Eq. 21)",
    "library_log_sd": "Spread of library size (σ in Eq. 21)",
    "mask_probability": "Technical dropout probability",
    "prior_noise_percentage": "Noise in prior knowledge as percentage",
}
X_LABELS = {
    "gene_propensity_sigma": "SD of gene propensity (σ)",
    "gamma_shape_parameter": "Gamma shape (α)",
    "tf_effect_log_mu": "μ = ln(expected value of edge effect factor)",
    "tf_effect_log_sigma": "SD of log TF effect factor (log scale)",
    "target_libsize": "Expected library size (log scale)",
    "library_log_sd": "SD of log library size (log scale)",
    "mask_probability": "Fraction of cell–gene entries masked",
    "prior_noise_percentage": "Prior edges rewired to non-targets (%)",
}
LOG_X = {"target_libsize", "library_log_sd", "tf_effect_log_sigma"}


def tick_label(parameter, value):
    if parameter == "target_libsize":
        exponent = math.log10(value)
        if np.isclose(exponent, round(exponent)):
            return f"$10^{{{round(exponent)}}}$"
        return f"{value:,g}"
    if parameter == "tf_effect_log_mu":
        return f"ln {math.exp(value):.3g}"
    return f"{value:g}"


def order_by_recovery(summary):
    means = summary.groupby("Method")["MWU_Significant_mean"].mean()
    return sorted(
        (method for method in METHODS if method in means.index),
        key=lambda method: -means[method],
    )


def plot_sweep(summary, default, output_file):
    parameter = summary["Parameter"].iloc[0]
    values = np.sort(summary["Value"].unique())
    methods = order_by_recovery(summary)
    default_hit = np.flatnonzero(np.isclose(values, default, rtol=1e-3, atol=1e-3))

    y_max = max(summary["MWU_Tests_mean"].max(), summary["MWU_Significant_mean"].max())

    with plt.rc_context(PLOT_STYLE):
        fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.9), sharex=True, sharey=True)
        fig.subplots_adjust(left=0.085, right=0.985, bottom=0.36, top=0.88, wspace=0.07)

        for ax, (task, title) in zip(axes, TASKS):
            table = summary.loc[summary["Direction"].eq(task)]
            if parameter in LOG_X:
                ax.set_xscale("log", base=10)
                ax.xaxis.set_minor_locator(NullLocator())

            if default_hit.size:
                ax.axvline(
                    values[default_hit[0]],
                    color=DEFAULT_COLOR,
                    linewidth=11,
                    zorder=0,
                    solid_capstyle="butt",
                )

            tested = (
                table.loc[~table["Method"].isin(AUCELL_METHODS)]
                .groupby("Value")["MWU_Tests_mean"]
                .max()
                .reindex(values)
            )
            ax.plot(
                values,
                tested,
                color=TESTED_COLOR,
                linestyle=TESTED_DASHES,
                linewidth=0.9,
                zorder=1,
            )

            for method in methods:
                mean = (
                    table.loc[table["Method"].eq(method)]
                    .set_index("Value")["MWU_Significant_mean"]
                    .reindex(values)
                    .to_numpy(dtype=float)
                )
                ax.plot(
                    values,
                    mean,
                    color=METHODS[method]["color"],
                    marker=MARKERS[method],
                    markeredgewidth=1.0,
                    solid_capstyle="round",
                    **METHOD_LINE,
                    zorder=3,
                    clip_on=False,
                )

            label_direction(ax, title)
            ax.set_xticks(values, [tick_label(parameter, v) for v in values])
            if default_hit.size:
                ax.get_xticklabels()[default_hit[0]].set_fontweight("bold")
            ax.set_xlabel(X_LABELS.get(parameter, parameter), fontsize=8.5)
            ax.margins(x=0.05)
            ax.set_ylim(0, y_max * 1.06)
            ax.grid(axis="x", visible=False)
            ax.grid(axis="y", color="#DCE1E6", linewidth=0.55, alpha=1)
            ax.spines[["top", "right"]].set_visible(False)
            ax.spines[["left", "bottom"]].set_linewidth(0.65)
            ax.tick_params(axis="both", length=3, width=0.65, pad=3, labelsize=8)
            if parameter == "tf_effect_log_mu":
                ax.tick_params(axis="x", labelsize=7.5)

        axes[0].set_ylabel("TFs recovered (MWU, BH ≤ 0.1)", fontsize=9)
        axes[1].tick_params(axis="y", left=False)

        fig.suptitle(
            TITLES.get(parameter, parameter),
            x=0.085,
            y=0.975,
            ha="left",
            fontsize=FIGURE_TITLE_SIZE,
        )

        method_handles = [
            Line2D(
                [],
                [],
                color=METHODS[m]["color"],
                marker=MARKERS[m],
                label=METHODS[m]["label"],
                **METHOD_LINE,
            )
            for m in methods
        ]
        guide_handles = [
            Line2D(
                [],
                [],
                color=TESTED_COLOR,
                linestyle=TESTED_DASHES,
                linewidth=0.9,
                label="Average number of TFs in analysis",
            )
        ]
        if default_hit.size:
            guide_handles.append(
                Patch(facecolor=DEFAULT_COLOR, edgecolor="none", label="Default value")
            )
        fig.legend(
            handles=method_handles,
            loc="lower center",
            bbox_to_anchor=(0.53, 0.065),
            ncols=len(method_handles),
            frameon=False,
            fontsize=8,
            columnspacing=1.1,
            handlelength=1.9,
            handletextpad=0.45,
        )
        fig.legend(
            handles=guide_handles,
            loc="lower center",
            bbox_to_anchor=(0.53, 0.005),
            ncols=len(guide_handles),
            frameon=False,
            fontsize=7.5,
            handlelength=2.4,
        )

        output_file.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_file, dpi=300, bbox_inches="tight", pad_inches=0.05)
        plt.close(fig)
    print(f"Saved: {output_file}")
