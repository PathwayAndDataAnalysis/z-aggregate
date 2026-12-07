from itertools import groupby
from pathlib import Path
from types import SimpleNamespace

import matplotlib.pyplot as plt
import pandas as pd
from benchmark_common import DATA_FILES, load_runs, stage_arguments
from matplotlib.ticker import (
    FixedLocator,
    FormatStrFormatter,
    LogFormatterSciNotation,
    MultipleLocator,
    NullLocator,
)
from sklearn.metrics import auc, roc_curve

FIGURE_SIZE = (4, 4)
PLOT_STYLE = {
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.labelsize": 10,
    "axes.linewidth": 0.8,
    "axes.edgecolor": "0.25",
    "axes.facecolor": "white",
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": "0.8",
    "grid.alpha": 0.3,
    "grid.linewidth": 0.5,
    "axes.spines.top": True,
    "axes.spines.right": True,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "xtick.direction": "out",
    "xtick.bottom": True,
    "ytick.direction": "out",
    "ytick.left": True,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
}

ROC_TASKS = ((1, "activated", "Activated TFs"), (-1, "inhibited", "Inhibited TFs"))
SWEEP_PANEL_COLORS = {"activated": "#F1F6FB", "inhibited": "#FCF4ED"}

METHODS: dict[str, dict[str, str]] = {
    "z-aggregate": {"label": "z-aggregate", "color": "#009E73"},
    "viper": {"label": "VIPER", "color": "#D55E00"},
    "ulm": {"label": "ULM", "color": "#0072B2"},
    "zscore": {"label": "zscore", "color": "#CC79A7"},
    "mlm": {"label": "MLM", "color": "#777777"},
    "aucell_positive": {"label": "AUCell(+)", "color": "#9467BD"},
    "aucell_negative": {"label": "AUCell(-)", "color": "#E69F00"},
}
PARAMETER_LABELS = {
    "gene_propensity_sigma": (
        "Parameter sweep for gene propensity shape and variance (σ in Eq. 17)"
    ),
    "gamma_shape_parameter": (
        "Parameter sweep for shape of the gamma distribution (α in Eq. 18)"
    ),
    "tf_effect_factor": "Parameter sweep for TF effect factor (f in Eq. 19)",
    "target_libsize": (
        "Parameter sweep for expected value of library size (μ in Eq. 20)"
    ),
    "library_log_sd": "Parameter sweep for variance of library size (σ in Eq. 20)",
    "mask_probability": "Parameter sweep for technical dropout probability",
    "prior_noise_percentage": "Parameter sweep for noise in prior knowledge as percentage",
}


def _draw_roc_curves(curves, title, output_file):
    fig, ax = plt.subplots(figsize=FIGURE_SIZE)
    fig.subplots_adjust(left=0.16, right=0.916, bottom=0.16, top=0.84)
    ax.set_box_aspect(1)
    ax.set_anchor("W")

    ax.plot(
        [0, 1],
        [0, 1],
        color="0.6",
        linestyle=(0, (4, 3)),
        linewidth=1,
        label="_nolegend_",
        zorder=0,
    )

    for method, fpr, tpr, roc_auc in sorted(
        curves, key=lambda curve: curve[3], reverse=True
    ):
        style = METHODS[method]
        ax.plot(
            fpr,
            tpr,
            label=f"{style.get('label', method)} ({roc_auc:.4f})",
            color=style["color"],
            linestyle=style.get("linestyle", "-"),
            linewidth=1.6,
            alpha=0.9,
            zorder=2,
        )

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)

    ticks = [0.00, 0.25, 0.50, 0.75, 1.00]
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_locator(FixedLocator(ticks))
        axis.set_major_formatter(FormatStrFormatter("%.2f"))

    for edge in ("top", "right"):
        ax.spines[edge].set_linewidth(0.4)
        ax.spines[edge].set_color("0.8")

    ax.tick_params(length=3, width=0.8, pad=3)

    ax.text(
        0.0,
        1.03,
        title,
        transform=ax.transAxes,
        fontsize=8,
        color="0.35",
        ha="left",
        va="bottom",
        zorder=5,
    )
    ax.set_xlabel("False Positive Rate", fontsize=7)
    ax.set_ylabel("True Positive Rate", fontsize=7)

    ax.legend(
        loc="lower right",
        frameon=True,
        facecolor="white",
        edgecolor="0.85",
        framealpha=0.7,
        fontsize=8,
        handlelength=2.4,
        handletextpad=0.6,
        labelspacing=0.7,
        borderpad=0.5,
    )

    try:
        fig.savefig(output_file, dpi=300, bbox_inches="tight", pad_inches=0.06)
        print(f"Saved to {output_file}")
    finally:
        plt.close(fig)


def plot_simulated_roc(adata, ground_truth, filename_prefix=None):
    """Return pooled cell–TF metrics and optionally write ROC figures."""
    results = []
    for direction, task, title in ROC_TASKS:
        curves = []
        for method in METHODS:
            scores = adata.obsm.get(f"score_{method}")
            if scores is None:
                continue
            if method.startswith("aucell_"):
                scores = scores.dropna()

            cells = ground_truth.index.intersection(scores.index)
            tfs = ground_truth.columns.intersection(scores.columns)
            if cells.empty or tfs.empty:
                continue

            y_true = (
                ground_truth.loc[cells, tfs].to_numpy().ravel() == direction
            ).astype(int)
            if not y_true.any():
                continue

            y_score = direction * scores.loc[cells, tfs].to_numpy().ravel()
            fpr, tpr, _ = roc_curve(y_true, y_score)
            roc_auc = auc(fpr, tpr)
            curves.append((method, fpr, tpr, roc_auc))
            results.append(
                {
                    "Task": task,
                    "Method": method,
                    "ROC_AUC": roc_auc,
                    "N_Cells": len(cells),
                    "N_TFs": len(tfs),
                    "N_Pos": int(y_true.sum()),
                    "N_Neg": int(len(y_true) - y_true.sum()),
                }
            )

        if not curves:
            print(f"Skipping {title}: no valid ground truth data found.")
        elif filename_prefix:
            output_file = f"{filename_prefix}_{task}.svg"
            with plt.rc_context(PLOT_STYLE):
                _draw_roc_curves(curves, title, output_file)

    return pd.DataFrame(results)


def _roc_filename_prefix(run):
    params = run["parameters"]
    name = "sim_roc_noisy" if run["use_noisy_prior"] else "sim_roc"
    parts = [
        name,
        f"tf-factor={params['tf_effect_factor']}",
        f"noise={params['prior_noise_percentage']}",
        f"sigma={params['gene_propensity_sigma']}",
    ]

    extra_labels = {
        "gamma_shape_parameter": "shape",
        "library_log_sd": "library-log-sd",
    }
    parameter = run.get("parameter")
    if parameter == "target_libsize" or extra_labels.keys() & params.keys():
        parts.append(f"library={params['target_libsize']:g}")
    parts.extend(
        f"{label}={params[key]:g}"
        for key, label in extra_labels.items()
        if key in params
    )
    if parameter == "mask_probability":
        parts.append(f"mask={params['mask_probability']:g}")
    if params["random_seed"] != 42:
        parts.append(f"seed={params['random_seed']}")

    return "_".join(parts)


def plot_run(run, root):
    root = Path(root)
    params = run["parameters"]
    setting = Path(run["experiment"]) / run["setting"]
    data_dir = root / "data" / setting
    score_dir = root / "scores" / setting
    output_dir = root / "results" / "roc" / run["experiment"]
    output_dir.mkdir(parents=True, exist_ok=True)
    prefix = output_dir / _roc_filename_prefix(run)
    metrics_file = root / "results" / "metrics" / "roc_metrics.tsv"

    scores = {
        f"score_{method}": pd.read_parquet(score_dir / f"{method}.parquet")
        for method in METHODS
        if not method.startswith("aucell_")
        or (score_dir / f"{method}.parquet").is_file()
    }
    ground_truth = pd.read_csv(
        data_dir / DATA_FILES["output_ground_truth_file"], sep="\t", index_col=0
    )

    metrics = plot_simulated_roc(
        SimpleNamespace(obsm=scores), ground_truth, filename_prefix=prefix
    )
    metrics = metrics.assign(
        Experiment=run["experiment"],
        Is_Noisy_Prior=run["use_noisy_prior"],
        **params,
    )

    metrics_file.parent.mkdir(parents=True, exist_ok=True)
    all_metrics = metrics
    if metrics_file.exists():
        previous = pd.read_csv(metrics_file, sep="\t")
        all_metrics = pd.concat([previous, metrics], ignore_index=True).drop_duplicates(
            subset=[
                "Experiment",
                "Is_Noisy_Prior",
                "Task",
                "Method",
                *params,
            ],
            keep="last",
        )

    all_metrics.to_csv(metrics_file, sep="\t", index=False)
    print(f"Saved ROC metrics: {metrics_file}")
    return metrics


def plot_auroc_sweep(metrics, parameter, values, output_file, *, reference_value=None):
    if metrics.empty:
        return

    parameter_label = PARAMETER_LABELS.get(parameter, parameter.replace("_", " "))
    values = sorted(values)
    markers = ("o", "s", "^", "D", "P", "v", "X")
    default_tick = values.index(reference_value) if reference_value in values else None
    lower = 0.45 if metrics["ROC_AUC"].min() >= 0.45 else 0.0
    log_x = parameter == "target_libsize"
    if log_x:
        if any(value <= 0 for value in values):
            raise ValueError(
                "Library-size sweep values must be positive for a log axis."
            )
        format_tick = LogFormatterSciNotation(base=10)
        tick_labels = [format_tick(value) for value in values]
    else:
        tick_labels = [f"{value:,g}" for value in values]

    with plt.rc_context(PLOT_STYLE):
        fig, (left, right) = plt.subplots(
            1, 2, figsize=(7.2, 3.4), sharex=True, sharey=True
        )
        if log_x:
            left.set_xscale("log", base=10)
            left.xaxis.set_minor_locator(NullLocator())
        fig.subplots_adjust(left=0.10, right=0.98, bottom=0.23, top=0.82, wspace=0.08)
        fig.suptitle(
            parameter_label,
            x=left.get_position().x0,
            y=0.973,
            ha="left",
            fontsize=11,
            fontweight="normal",
        )
        method_handles = {}
        guide_handles = {}

        for ax, (_, task, title) in zip((left, right), ROC_TASKS, strict=True):
            ax.set_facecolor(SWEEP_PANEL_COLORS[task])
            data = metrics.loc[metrics["Task"].eq(task)]
            table = data.pivot(index=parameter, columns="Method", values="ROC_AUC")
            table = table.reindex(values)

            guide_handles["chance"] = ax.axhline(
                0.5,
                color="#5C6671",
                linestyle=(0, (4, 3)),
                linewidth=0.85,
                label="Random AUC (0.5)",
                zorder=1,
            )
            for (method, style), marker in zip(METHODS.items(), markers, strict=True):
                if method not in table:
                    continue

                (line,) = ax.plot(
                    values,
                    table[method],
                    label=style["label"],
                    color=style["color"],
                    marker=marker,
                    markersize=4.8,
                    markeredgewidth=1.05,
                    markerfacecolor="white",
                    linestyle="-",
                    linewidth=1.4,
                    solid_capstyle="round",
                    clip_on=False,
                )
                method_handles[method] = line

            ax.set_title(title, loc="left", fontweight="normal", fontsize=10, pad=8)
            ax.set_xticks(values, tick_labels)
            ax.margins(x=0.045)
            ax.spines[["top", "right"]].set_visible(False)
            ax.spines[["left", "bottom"]].set_linewidth(0.65)
            ax.tick_params(axis="both", length=3, width=0.65, pad=4, labelsize=8.5)
            ax.grid(axis="x", visible=False)
            ax.grid(axis="y", color="#DCE1E6", linewidth=0.55, alpha=1)

        if default_tick is not None:
            x_min, x_max = left.get_xlim()
            left.set_xlim(x_min, x_max)
            scale = left.xaxis.get_transform()
            low, high, center = scale.transform([x_min, x_max, reference_value])
            half_width = 0.035 * (high - low)
            band_min, band_max = scale.inverted().transform(
                [center - half_width, center + half_width]
            )
            for ax in (left, right):
                ax.get_xticklabels()[default_tick].set_fontweight("bold")
                guide_handles["default"] = ax.axvspan(
                    band_min,
                    band_max,
                    facecolor="#E0E6EC",
                    edgecolor="none",
                    label="Default value",
                    zorder=0.25,
                )

        left.set_ylabel("ROC AUC", labelpad=8)
        left.set_ylim(lower, 1.0)
        left.yaxis.set_major_locator(MultipleLocator(0.1))
        left.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
        right.tick_params(axis="y", left=False, labelleft=False)
        right.spines["left"].set_visible(False)

        fig.legend(
            handles=[
                method_handles[name] for name in METHODS if name in method_handles
            ],
            loc="lower center",
            bbox_to_anchor=(0.54, 0.093),
            ncols=max(1, len(method_handles)),
            frameon=False,
            borderaxespad=0,
            fontsize=8.3,
            columnspacing=1.35,
            handlelength=2.0,
            handletextpad=0.55,
        )
        fig.legend(
            handles=[
                guide_handles[name]
                for name in ("chance", "default")
                if name in guide_handles
            ],
            loc="lower center",
            bbox_to_anchor=(0.54, 0.022),
            ncols=2,
            frameon=False,
            borderaxespad=0,
            fontsize=8,
            handlelength=2.5,
        )
        output_file.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(
            output_file,
            metadata={
                "Title": parameter_label,
                "Description": (
                    "Pooled cell–TF ROC AUC for activated and inhibited TFs, "
                    "shown separately for each method."
                ),
            },
        )
        plt.close(fig)

    print(f"Saved AUROC sweep: {output_file}")


def main():
    args = stage_arguments(__doc__).parse_args()
    runs = load_runs(args.config, args.experiment, args.setting)

    for experiment, group in groupby(runs, key=lambda run: run["experiment"]):
        experiment_runs = list(group)
        parameter = experiment_runs[0]["parameter"]
        values = {run["parameters"][parameter] for run in experiment_runs}
        metrics = pd.concat(
            [plot_run(run, args.root) for run in experiment_runs], ignore_index=True
        )
        output_file = args.root / "results" / "auroc" / f"{experiment}.svg"
        plot_auroc_sweep(
            metrics,
            parameter,
            values,
            output_file,
            reference_value=experiment_runs[0]["reference_value"],
        )


if __name__ == "__main__":
    main()
