import multiprocessing
import os
import re
import warnings
from collections import Counter, deque
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from copy import copy
from pathlib import Path
from textwrap import fill
from typing import NamedTuple

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from common import (
    DATASETS_DIR,
    METHOD_STYLES,
    PAIRWISE_DIRS,
    PRIOR_LABELS,
    PRIOR_TYPE,
    PRIORS,
    RESULTS_DIR,
    WEIGHT_LABELS,
    WEIGHT_TYPE,
    WEIGHTS,
    load_dataset_params,
    method_label,
    score_path,
    select_datasets,
    write_table,
)
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Rectangle
from matplotlib.ticker import (
    FixedLocator,
    FormatStrFormatter,
    MaxNLocator,
    StrMethodFormatter,
)
from matplotlib.transforms import blended_transform_factory
from tqdm.auto import tqdm

warnings.filterwarnings("ignore", category=FutureWarning)

MIN_POS_CELLS = 2
MIN_NEG_CELLS = 2
SAVE_FORMAT = "svg"
DEFAULT_JOBS = min(8, os.cpu_count() or 1)
DPI = 300
ROC_FIGURE_SIZE = (4, 4)
ROC_STYLE = {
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

ROC_METHOD_STYLES = {
    f"{name}_{WEIGHT_TYPE}": style for name, style in METHOD_STYLES.items()
}
ROC_WEIGHT_STYLES = {
    f"z-aggregate_{weight}": {"label": WEIGHT_LABELS[weight], "color": color}
    for weight, color in zip(WEIGHTS, ["#009E73", "#0072B2", "#D55E00", "#CC79A7"])
}
ROC_PRIOR_STYLES = {
    f"z-aggregate_{prior}_{WEIGHT_TYPE}": {"label": PRIOR_LABELS[prior], "color": color}
    for prior, color in zip(PRIORS, ["#009E73", "#D55E00", "#0072B2", "#CC79A7"])
}


def sanitize_filename(text: str) -> str:
    text = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(text))
    return re.sub(r"_+", "_", text).strip("_")


def compute_curves(y_true: np.ndarray, y_score: np.ndarray) -> dict:
    from sklearn.metrics import roc_auc_score, roc_curve

    fpr, tpr, _ = roc_curve(y_true, y_score)
    return {
        "roc_auc": float(roc_auc_score(y_true, y_score)),
        "fpr": fpr,
        "tpr": tpr,
        "n_pos": int((y_true == 1).sum()),
        "n_neg": int((y_true == 0).sum()),
    }


def compute_tf_curves(
    tf, shared_cells, y_true, method_scores, required_methods, is_activation
) -> dict[str, dict]:
    curves = {}
    for method in required_methods:
        y_score = pd.to_numeric(
            method_scores[method].loc[shared_cells, tf], errors="coerce"
        ).to_numpy(dtype=float)
        if not np.isfinite(y_score).all():
            return {}
        if not is_activation:
            y_score = -y_score
        curves[method] = compute_curves(y_true, y_score)
    return curves


def plot_tf_curves(
    dataset_name: str,
    tf: str,
    curves_by_method: dict[str, dict],
    dataset_plot_dir: Path,
    styles: dict[str, dict[str, str]],
) -> None:
    dataset_label = fill(dataset_name, width=48)

    with plt.rc_context(ROC_STYLE):
        fig, ax = plt.subplots(figsize=ROC_FIGURE_SIZE)
        try:
            fig.subplots_adjust(left=0.16, right=0.916, bottom=0.16, top=0.84)
            ax.set_box_aspect(1)
            ax.set_anchor("W")
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)

            ticks = [0.00, 0.25, 0.50, 0.75, 1.00]
            ax.xaxis.set_major_locator(FixedLocator(ticks))
            ax.yaxis.set_major_locator(FixedLocator(ticks))
            ax.xaxis.set_major_formatter(FormatStrFormatter("%.2f"))
            ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
            for edge in ("top", "right"):
                ax.spines[edge].set_linewidth(0.4)
                ax.spines[edge].set_color("0.8")
            ax.tick_params(length=3, width=0.8, pad=3)

            ax.text(
                0.04,
                0.95,
                tf,
                transform=ax.transAxes,
                fontsize=12,
                fontweight="bold",
                color="0.15",
                ha="left",
                va="top",
                zorder=5,
            )
            counts = next(iter(curves_by_method.values()))
            header = (
                f"{dataset_label}\nCells: {counts['n_pos']:,} perturbed; "
                f"{counts['n_neg']:,} control"
            )
            ax.text(
                0,
                1.03,
                header,
                transform=ax.transAxes,
                fontsize=8,
                color="0.35",
                ha="left",
                va="bottom",
                linespacing=1.2,
            )

            ranked_methods = sorted(
                curves_by_method.items(),
                key=lambda item: item[1]["roc_auc"],
                reverse=True,
            )
            for method_name, payload in ranked_methods:
                style = styles[method_name]
                ax.plot(
                    payload["fpr"],
                    payload["tpr"],
                    color=style["color"],
                    alpha=0.9,
                    linestyle="-",
                    linewidth=1.6,
                    label=f"{style['label']} ({payload['roc_auc']:.4f})",
                )

            ax.plot(
                [0, 1],
                [0, 1],
                color="0.6",
                linestyle=(0, (4, 3)),
                linewidth=1,
                label="_nolegend_",
                zorder=0,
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

            output = dataset_plot_dir / f"{sanitize_filename(tf)}_roc.{SAVE_FORMAT}"
            fig.savefig(output, dpi=DPI, bbox_inches="tight", pad_inches=0.06)
        finally:
            plt.close(fig)


FIGURE_POOLS: dict[int, ProcessPoolExecutor] = {}


def use_agg_backend() -> None:
    matplotlib.use("Agg")


class FigureQueue:
    """Saves ROC figures inline (``jobs=1``) or in ``jobs`` worker processes.

    Curves are computed in the main process; workers only draw and save, so
    the figures are the same either way.
    """

    def __init__(self, jobs: int = DEFAULT_JOBS):
        self.jobs = max(1, int(jobs))
        self.pending = deque()

    def submit(self, label: str, *args) -> None:
        if self.jobs == 1:
            try:
                plot_tf_curves(*args)
            except Exception as err:
                raise RuntimeError(f"ROC failed for {label}") from err
            return
        if self.jobs not in FIGURE_POOLS:
            FIGURE_POOLS[self.jobs] = ProcessPoolExecutor(
                self.jobs,
                mp_context=multiprocessing.get_context("spawn"),
                initializer=use_agg_backend,
            )
        pool = FIGURE_POOLS[self.jobs]
        self.pending.append((label, pool.submit(plot_tf_curves, *args)))
        while len(self.pending) > 4 * self.jobs:
            self.wait_oldest()

    def wait_oldest(self) -> None:
        label, future = self.pending.popleft()
        try:
            future.result()
        except Exception as err:
            raise RuntimeError(f"ROC failed for {label}") from err

    def close(self) -> None:
        try:
            while self.pending:
                self.wait_oldest()
        finally:
            for _, future in self.pending:
                future.cancel()
            self.pending.clear()


def methods_roc_rows(dataset, tf, curves):
    return [
        {
            "Dataset": dataset,
            "TF": tf,
            "Method": method,
            "Method_Label": method_label(method),
            "N_Pos": metrics["n_pos"],
            "N_Neg": metrics["n_neg"],
            "ROC_AUC": metrics["roc_auc"],
            "Plotted_Methods": ";".join(curves),
            "Omitted_Methods": ";".join(
                name for name in ROC_METHOD_STYLES if name not in curves
            ),
            "N_Plotted_Methods": len(curves),
        }
        for method, metrics in curves.items()
    ]


def weights_roc_rows(dataset, tf, curves):
    return [
        {
            "Dataset": dataset,
            "TF": tf,
            "Method": method,
            "Method_Label": ROC_WEIGHT_STYLES[method]["label"],
            "N_Pos": metrics["n_pos"],
            "N_Neg": metrics["n_neg"],
            "ROC_AUC": metrics["roc_auc"],
        }
        for method, metrics in curves.items()
    ]


def priors_roc_rows(dataset, tf, curves):
    return [
        {
            "Dataset": dataset,
            "TF": tf,
            "Prior_Type": method.removeprefix("z-aggregate_").removesuffix(
                f"_{WEIGHT_TYPE}"
            ),
            "Method": method,
            "Method_Label": ROC_PRIOR_STYLES[method]["label"],
            "N_Pos": metrics["n_pos"],
            "N_Control": metrics["n_neg"],
            "ROC_AUC": metrics["roc_auc"],
        }
        for method, metrics in curves.items()
    ]


def save_plain_tsv(table: pd.DataFrame, path: Path, *, announce: bool) -> None:
    table.to_csv(path, sep="\t", index=False)


class ROCSpec(NamedTuple):
    folder: str
    styles: dict[str, dict[str, str]]
    available_only: bool
    score_path: Callable[[str, str], Path]
    rows: Callable
    columns: list[str]
    table_name: str
    write: Callable


ROC_SPECS = {
    "methods": ROCSpec(
        "methods_comparison",
        ROC_METHOD_STYLES,
        True,
        lambda dataset, key: score_path(dataset, key.removesuffix(f"_{WEIGHT_TYPE}")),
        methods_roc_rows,
        [
            "Dataset",
            "TF",
            "Method",
            "Method_Label",
            "N_Pos",
            "N_Neg",
            "ROC_AUC",
            "Plotted_Methods",
            "Omitted_Methods",
            "N_Plotted_Methods",
        ],
        f"tf_curve_metrics_{PRIOR_TYPE}_{WEIGHT_TYPE}.tsv",
        write_table,
    ),
    "weights": ROCSpec(
        "weights_comparison",
        ROC_WEIGHT_STYLES,
        False,
        lambda dataset, key: score_path(
            dataset, "z-aggregate", weight=key.removeprefix("z-aggregate_")
        ),
        weights_roc_rows,
        ["Dataset", "TF", "Method", "Method_Label", "N_Pos", "N_Neg", "ROC_AUC"],
        f"tf_curve_metrics_{PRIOR_TYPE}_weight-strategies.tsv",
        save_plain_tsv,
    ),
    "priors": ROCSpec(
        "priors_comparison",
        ROC_PRIOR_STYLES,
        False,
        lambda dataset, key: score_path(
            dataset,
            "z-aggregate",
            key.removeprefix("z-aggregate_").removesuffix(f"_{WEIGHT_TYPE}"),
        ),
        priors_roc_rows,
        [
            "Dataset",
            "TF",
            "Prior_Type",
            "Method",
            "Method_Label",
            "N_Pos",
            "N_Control",
            "ROC_AUC",
        ],
        f"tf_curve_metrics_prior-knowledge_{WEIGHT_TYPE}_matchedTFs.tsv",
        save_plain_tsv,
    ),
}


def available_datasets(params: dict) -> dict[str, tuple[bool, list[str]]]:
    selected = {}
    for name, dataset_params in params.items():
        if not (DATASETS_DIR / f"{name}.h5ad").is_file():
            print(f"Skipping {name}: missing {DATASETS_DIR / f'{name}.h5ad'}")
            continue
        selected[name] = (
            dataset_params["is_activation"],
            dataset_params["common_perturbed_tfs"],
        )
    return selected


def matched_prior_datasets(datasets: list[str] | None) -> dict[str, dict]:
    params_by_prior = {prior: load_dataset_params(prior) for prior in PRIORS}
    names = sorted(
        set.intersection(*(set(params) for params in params_by_prior.values()))
    )
    if datasets is not None:
        unknown = set(datasets) - set(names)
        if unknown:
            raise ValueError(f"Datasets not shared by all priors: {sorted(unknown)}")
        names = [name for name in names if name in datasets]

    matched = {}
    for name in names:
        tfs = sorted(
            set.intersection(
                *(set(params_by_prior[p][name]["common_perturbed_tfs"]) for p in PRIORS)
            )
        )
        if not tfs:
            print(f"Skipping {name}: no matched TFs across priors")
            continue
        matched[name] = {
            "is_activation": bool(params_by_prior[PRIORS[0]][name]["is_activation"]),
            "common_perturbed_tfs": tfs,
        }
    return matched


def roc_datasets(
    analysis: str, datasets: list[str] | None = None
) -> dict[str, tuple[bool, list[str]]]:
    if analysis == "priors":
        return available_datasets(matched_prior_datasets(datasets))
    return available_datasets(
        select_datasets(load_dataset_params(PRIOR_TYPE), datasets)
    )


class ROCComparison:
    """Per-TF ROC figures and the curve-metrics table of one comparison.

    Feed it one dataset at a time with :meth:`add_dataset` (the statistics
    pass hands over the tables it already loaded), then call :meth:`finish`.
    """

    def __init__(self, analysis: str, jobs: int = DEFAULT_JOBS):
        self.analysis = analysis
        self.spec = ROC_SPECS[analysis]
        self.plot_dir = RESULTS_DIR / self.spec.folder / "roc"
        self.plot_dir.mkdir(parents=True, exist_ok=True)
        self.figures = FigureQueue(jobs)
        self.rows: list[dict] = []

    def score_paths(self, dataset: str) -> dict[str, Path]:
        return {key: self.spec.score_path(dataset, key) for key in self.spec.styles}

    def add_dataset(
        self,
        dataset: str,
        is_activation: bool,
        tfs: list[str],
        conditions: pd.Series,
        tables: dict[str, pd.DataFrame],
    ) -> None:
        print(f"\n{'=' * 60}\nROC curves {dataset}\n{'=' * 60}")
        styles = self.spec.styles
        method_scores = {}
        for key, path in self.score_paths(dataset).items():
            if key in tables:
                method_scores[key] = tables[key]
            elif self.spec.available_only:
                print(f"Unavailable {dataset} | {key}: missing {path.name}")
                method_scores[key] = pd.DataFrame(columns=tfs, dtype=float)
            else:
                raise FileNotFoundError(f"Missing score file: {path}")

        if not conditions.index.is_unique:
            raise ValueError(f"Duplicate cell IDs in {dataset}")
        dataset_dir = self.plot_dir / dataset
        dataset_dir.mkdir(parents=True, exist_ok=True)
        labels = conditions.to_numpy()
        control = np.flatnonzero(labels == "control")
        positions = {
            key: table.index.get_indexer(conditions.index)
            for key, table in method_scores.items()
        }

        for tf in tqdm(tfs, desc=f"ROC curves {dataset}"):
            label = f"{dataset} | {tf}"
            try:
                curves = tf_roc_curves(
                    tf,
                    labels,
                    control,
                    method_scores,
                    positions,
                    styles,
                    is_activation,
                    available_only=self.spec.available_only,
                )
            except Exception as err:
                raise RuntimeError(f"ROC failed for {label}") from err
            if curves:
                plotted = {name: styles[name] for name in curves}
                self.figures.submit(label, dataset, tf, curves, dataset_dir, plotted)
                self.rows.extend(self.spec.rows(dataset, tf, curves))

    def finish(self) -> None:
        self.figures.close()
        out_file = self.plot_dir / self.spec.table_name
        table = pd.DataFrame(self.rows, columns=self.spec.columns)
        self.spec.write(table, out_file, announce=False)
        print(f"\nSaved summary metrics: {out_file}")


def tf_roc_curves(
    tf,
    labels,
    control,
    method_scores,
    positions,
    styles,
    is_activation,
    *,
    available_only,
) -> dict[str, dict]:
    perturbed = np.flatnonzero(labels == tf)
    if len(perturbed) < MIN_POS_CELLS:
        return {}
    selected = np.r_[perturbed, control]
    positive = np.r_[np.ones(len(perturbed), bool), np.zeros(len(control), bool)]

    values = {}
    for name in styles:
        table = method_scores.get(name)
        if table is None or tf not in table.columns:
            if available_only:
                continue
            return {}
        rows = positions[name][selected]
        column = pd.to_numeric(table[tf], errors="coerce").to_numpy(dtype=float)
        values[name] = np.where(rows >= 0, column[rows], np.nan)

    if available_only:
        values = {
            name: scores
            for name, scores in values.items()
            if (np.isfinite(scores) & positive).sum() >= MIN_POS_CELLS
            and (np.isfinite(scores) & ~positive).sum() >= MIN_NEG_CELLS
        }
        if not values:
            return {}

    shared = np.logical_and.reduce([np.isfinite(v) for v in values.values()])
    y_true = positive[shared].astype(int)
    if (y_true == 1).sum() < MIN_POS_CELLS or (y_true == 0).sum() < MIN_NEG_CELLS:
        return {}

    curves = {}
    for name, scores in values.items():
        y_score = scores[shared]
        curves[name] = compute_curves(y_true, y_score if is_activation else -y_score)
    return curves


def plot_scenic_roc(
    datasets: list[str] | None = None, *, jobs: int = DEFAULT_JOBS
) -> None:
    import scenic

    columns = ["Dataset", "TF", "Method", "N_Pos", "N_Neg", "ROC_AUC", "AUCell_Module"]
    for comparison in scenic.COMPARISONS:
        output_dir = scenic.result_directory(comparison, "roc")
        styles = scenic.comparison_methods(comparison)
        rows = []
        figures = FigureQueue(jobs)
        for dataset in scenic.selected_datasets(datasets):
            print(f"\n{dataset}")
            conditions, scores, tfs = scenic.load_dataset(dataset, comparison)
            dataset_dir = output_dir / dataset
            dataset_dir.mkdir(parents=True, exist_ok=True)
            is_activation = scenic.DATASETS[dataset]["is_activation"]

            for tf, labels, matrix in scenic.iter_tf_comparisons(
                conditions, scores, tfs
            ):
                y = (labels == tf).to_numpy(dtype=int)
                curves = compute_tf_curves(
                    tf, matrix.index, y, scores, styles, is_activation
                )
                figures.submit(
                    f"{dataset} | {tf}", dataset, tf, curves, dataset_dir, styles
                )
                for method, curve in curves.items():
                    rows.append(
                        {
                            "Dataset": dataset,
                            "TF": tf,
                            "Method": method,
                            "N_Pos": curve["n_pos"],
                            "N_Neg": curve["n_neg"],
                            "ROC_AUC": curve["roc_auc"],
                            "AUCell_Module": "positive",
                        }
                    )
            print(f"  Plots: {dataset_dir}")
        figures.close()

        metrics = pd.DataFrame(rows, columns=columns)
        scenic.write_table(metrics, output_dir / "tf_curve_metrics.tsv")
        summary = metrics.groupby(["Dataset", "Method"], as_index=False).agg(
            N_TFs=("TF", "size"),
            Mean_ROC_AUC=("ROC_AUC", "mean"),
            SD_ROC_AUC=("ROC_AUC", "std"),
        )
        scenic.write_table(summary, output_dir / "dataset_performance_summary.tsv")
        print(f"Saved {len(metrics)} paired metric rows under {output_dir}")


ALPHA_FDR = 0.1
SIGNIFICANT_COL = "Significant_FDR_BH"
SUMMARY_DIR = RESULTS_DIR / "significance_summary_plots"
SUMMARY_STYLE = {
    "font.family": "DejaVu Sans",
    "figure.dpi": 120,
    "savefig.dpi": 300,
    "font.size": 18,
    "axes.titlesize": 16,
    "axes.titleweight": "regular",
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
}
AVAILABLE_RESULTS_LABEL = "Available results per method"
UPSET_METHODS = {
    "z-aggregate": "z-aggregate",
    "viper": "VIPER",
    "ulm": "ULM",
    "zscore": "zscore",
    "AUCell(+)": "AUCell(+)",
    "AUCell(-)": "AUCell(-)",
}
UPSET_COLOR = "#41484D"
METHOD_COLORS = {style["label"]: style["color"] for style in METHOD_STYLES.values()}
VENN_ALPHA = 0.70
VENN_FIGURE_SIZE = (9.5, 9.5)
VENN_WEIGHTS = {
    weight: {"label": WEIGHT_LABELS[weight], "color": color}
    for weight, color in zip(WEIGHTS, ["#009E73", "#0072B2", "#E69F00", "#CC79A7"])
}
VENN_PRIORS = {
    prior: {"label": PRIOR_LABELS[prior], "color": color}
    for prior, color in zip(PRIORS, ["#009E73", "#D55E00", "#0072B2", "#CC79A7"])
}


class UpSetView(NamedTuple):
    figure: Figure
    membership: pd.DataFrame
    intersections: pd.DataFrame
    coverage: pd.DataFrame


def as_bool(series: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False)
    return series.astype(str).str.strip().str.lower().isin(["true", "1", "yes", "y"])


def read_mwu_pairs(path: Path, group_col: str) -> pd.DataFrame:
    frame = pd.read_csv(path, sep="\t")
    frame.columns = frame.columns.astype(str).str.strip()
    required = ["Dataset", "TF", group_col, "Adjusted_P_Value", SIGNIFICANT_COL]
    missing = sorted(set(required) - set(frame.columns))
    if missing:
        raise ValueError(f"{path} is missing required columns: {missing}")

    frame = frame[required].copy()
    for column in ["Dataset", "TF", group_col]:
        frame[column] = (
            frame[column]
            .astype("string")
            .str.strip()
            .replace({"": pd.NA, "nan": pd.NA, "None": pd.NA})
        )
    frame["Adjusted_P_Value"] = pd.to_numeric(
        frame["Adjusted_P_Value"], errors="coerce"
    )
    return frame


def load_method_sets(alpha: float):
    path = RESULTS_DIR / "methods_comparison" / "statistics" / "mwu_tests.tsv"
    frame = read_mwu_pairs(path, "Method")
    frame = frame.loc[frame["Method"].isin(UPSET_METHODS)]
    tested_columns = ["Dataset", "TF", "Method", "Adjusted_P_Value"]
    valid = frame[tested_columns].notna().all(axis=1) & np.isfinite(
        frame["Adjusted_P_Value"]
    )
    if (~valid).any():
        print(
            f"Excluded {(~valid).sum():,} rows without a valid pair "
            "or adjusted p-value."
        )
    frame = frame.loc[valid].copy()
    if not frame["Adjusted_P_Value"].between(0, 1).all():
        raise ValueError("Adjusted MWU p-values must be between 0 and 1.")
    if frame.duplicated(["Dataset", "TF", "Method"]).any():
        raise ValueError("Duplicate dataset–TF–method MWU results need review.")
    missing_methods = sorted(set(UPSET_METHODS) - set(frame["Method"]))
    if missing_methods:
        print(
            f"No valid MWU results for: {missing_methods}; showing zero tested pairs."
        )
    if any(
        frame[column].str.contains(" | ", regex=False).any()
        for column in ("Dataset", "TF")
    ):
        raise ValueError("The pair identifier separator occurs in Dataset or TF.")

    frame["Dataset_TF"] = frame["Dataset"].astype(str) + " | " + frame["TF"].astype(str)
    significant = frame.loc[
        as_bool(frame[SIGNIFICANT_COL]) & frame["Adjusted_P_Value"].le(alpha)
    ]
    print(
        f"Methods ({path.name}): {len(significant):,} significant rows "
        f"from {len(frame):,} total rows at FDR <= {alpha}"
    )

    def sets_of(table):
        return {
            label: set(table.loc[table["Method"].eq(key), "Dataset_TF"])
            for key, label in UPSET_METHODS.items()
        }

    return sets_of(significant), sets_of(frame)


def round_bar_corners(axis, rectangles, radius_points: float = 1.2) -> None:
    radius_pixels = radius_points * axis.figure.dpi / 72
    for rectangle in rectangles:
        transform = rectangle.get_data_transform()
        corners = transform.transform(rectangle.get_bbox().get_points())
        left, bottom = corners.min(axis=0)
        width, height = corners.max(axis=0) - corners.min(axis=0)
        if width == 0 or height == 0:
            continue
        radius = min(radius_pixels, min(width, height) * 0.2)
        rounded = FancyBboxPatch(
            (left, bottom),
            width,
            height,
            boxstyle=f"round,pad=0,rounding_size={radius}",
        )
        path = rounded.get_path().transformed(transform.inverted())
        rectangle.set_clip_path(path, transform)


def plot_method_upset(sets, *, alpha: float = ALPHA_FDR):
    labels = sorted(sets, key=lambda label: len(sets[label]), reverse=True)
    union = sorted(set().union(*sets.values()))
    if not union:
        raise ValueError("No significant dataset–TF pairs to plot at this threshold.")

    membership = pd.DataFrame(
        {label: [pair in sets[label] for pair in union] for label in labels},
        index=pd.Index(union, name="Dataset_TF"),
        dtype=bool,
    )
    pattern_counts = Counter(membership.itertuples(index=False, name=None))
    patterns = sorted(
        pattern_counts,
        key=lambda pattern: (-pattern_counts[pattern], -sum(pattern), pattern),
    )
    intersections = pd.DataFrame(patterns, columns=labels)
    intersections["Intersection_Size"] = [pattern_counts[p] for p in patterns]
    intersections["Number_of_Methods"] = [sum(p) for p in patterns]
    intersections.index = pd.RangeIndex(1, len(intersections) + 1, name="Intersection")

    counts = intersections["Intersection_Size"].to_numpy()
    active = intersections[labels].to_numpy(dtype=bool).T
    set_sizes = membership.sum().to_numpy(dtype=int)
    if counts.sum() != len(union) or not np.array_equal(active @ counts, set_sizes):
        raise AssertionError("Intersection counts do not reconstruct the input sets.")

    n_methods, n_intersections = active.shape
    x = np.arange(n_intersections)
    y = np.arange(n_methods)
    matrix_width = max(7.5, 0.34 * n_intersections)
    style = {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "font.weight": "normal",
        "axes.labelsize": 11,
        "axes.labelweight": "normal",
        "axes.titleweight": "normal",
        "axes.edgecolor": "#9AA4AA",
        "axes.linewidth": 0.7,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "xtick.color": "#45545D",
        "ytick.color": "#45545D",
        "xtick.major.size": 3,
        "ytick.major.size": 3,
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
        "text.color": "#263238",
        "axes.labelcolor": "#263238",
        "figure.dpi": 120,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
    }
    with plt.rc_context(style):
        fig = plt.figure(figsize=(1.1 * (1.8 + matrix_width), 6.6), facecolor="white")
        grid = fig.add_gridspec(
            2,
            2,
            width_ratios=[1.4, matrix_width],
            height_ratios=[3.5, 2.1],
            left=0.07,
            right=0.985,
            bottom=0.14,
            top=0.81,
            wspace=0.035,
            hspace=0.04,
        )
        ax_counts = fig.add_subplot(grid[0, 1])
        ax_matrix = fig.add_subplot(grid[1, 1], sharex=ax_counts)
        ax_labels = fig.add_subplot(grid[1, 0], sharey=ax_matrix)

        bars = ax_counts.bar(
            np.arange(len(counts)), counts, width=0.68, color=UPSET_COLOR, zorder=3
        )
        ax_counts.bar_label(bars, fmt="{:,.0f}", padding=3, fontsize=10)
        locator = MaxNLocator(nbins=5, integer=True, steps=[1, 2, 2.5, 5, 10])
        top = max(max(counts), 1) * 1.15 + 1
        ticks = locator.tick_values(0, top)
        ax_counts.set_yticks(ticks[ticks <= top])
        ax_counts.set_ylim(0, top)
        ax_counts.spines["left"].set_bounds(0, top)
        ax_counts.spines[["top", "right"]].set_visible(False)
        ax_counts.grid(
            axis="y", color="#E6EAED", linewidth=0.7, linestyle=(0, (1, 3)), zorder=0
        )
        ax_counts.set_ylabel("Significant dataset-TF pairs", labelpad=12)
        ax_counts.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        ax_counts.tick_params(axis="x", bottom=False, labelbottom=False)
        ax_counts.spines["bottom"].set_visible(False)

        row_bands = {axis: [] for axis in (ax_labels, ax_matrix)}
        for row in y[1::2]:
            for axis, bands in row_bands.items():
                band = Rectangle(
                    (0, row - 0.5),
                    1,
                    1,
                    transform=axis.get_yaxis_transform(),
                    facecolor="#F5F7F8",
                    edgecolor="none",
                    zorder=0,
                )
                axis.add_patch(band)
                bands.append(band)
        ax_matrix.scatter(
            np.repeat(x, n_methods),
            np.tile(y, n_intersections),
            s=78,
            color="#E0E4E7",
            edgecolors="none",
            zorder=1,
        )
        for column in x:
            members = np.flatnonzero(active[:, column])
            if len(members) > 1:
                ax_matrix.plot(
                    [column, column],
                    [members.min(), members.max()],
                    color=UPSET_COLOR,
                    linewidth=1.7,
                    zorder=2,
                )
            ax_matrix.scatter(
                np.full(len(members), column),
                members,
                s=110,
                color=UPSET_COLOR,
                edgecolors="none",
                zorder=3,
            )
        ax_matrix.set_xlim(-0.65, n_intersections - 0.35)
        ax_matrix.set_ylim(n_methods - 0.5, -0.5)
        ax_matrix.set_axis_off()

        ax_labels.set_xlim(0, 1)
        for row, label in enumerate(labels):
            ax_labels.text(
                0.96,
                row,
                label,
                ha="right",
                va="center",
                fontsize=10,
                fontweight="bold" if row == 0 else "normal",
            )
        ax_labels.set_axis_off()

        for text, size, offset in (
            ("Exact overlap of significant dataset-TF pairs among methods", 12, 40),
            (
                "One-sided MWU, BH ≤ 0.1 within dataset and method; available results",
                10,
                22,
            ),
        ):
            ax_counts.annotate(
                text,
                xy=(0.01, 1),
                xycoords=("figure fraction", "axes fraction"),
                xytext=(0, offset),
                textcoords="offset points",
                fontsize=size,
            )
        fig.set_label(f"{AVAILABLE_RESULTS_LABEL} | BH-adjusted MWU p ≤ {alpha:g}")
        round_bar_ends(ax_counts, bars, "top")
        for axis, bands in row_bands.items():
            round_bar_corners(axis, bands, radius_points=2.5)

    return fig, membership, intersections


def plot_methods_upset(alpha: float = ALPHA_FDR) -> UpSetView | None:
    if not np.isfinite(alpha) or not 0 <= alpha <= 1:
        raise ValueError("The adjusted p-value threshold must be between 0 and 1.")
    sets, tested_sets = load_method_sets(alpha)
    if not any(sets.values()):
        print("No significant dataset–TF pairs to plot at this threshold.")
        return None
    if any(not sets[label].issubset(tested_sets[label]) for label in sets):
        raise ValueError(
            "A significant pair is missing from its method's tested pairs."
        )

    with plt.rc_context(SUMMARY_STYLE):
        fig, membership, intersections = plot_method_upset(sets, alpha=alpha)
        coverage = pd.DataFrame(
            {
                "Tested pairs": {label: len(tested_sets[label]) for label in sets},
                "Significant pairs": membership.sum(),
            },
            index=membership.columns,
        ).rename_axis("Method")

        SUMMARY_DIR.mkdir(parents=True, exist_ok=True)
        output = SUMMARY_DIR / "methods_upset_available.svg"
        with plt.rc_context({"svg.fonttype": "none", "pdf.fonttype": 42}):
            fig.savefig(
                output, dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0
            )
    plt.close(fig)
    print(f"Saved: {output}")
    return UpSetView(fig, membership, intersections, coverage)


TOTALS_TABLE = [
    ("MWU\nsignificant", "Significant pairs", 2.1),
    ("DeLong\ntests", "DeLong_Top2_Tests", 3.17),
    ("DeLong\nsignificant", "Best_Count_DeLong_Significant", 4.46),
]
TOTALS_TABLE_WIDTH = 4.59
TOTALS_FONT_SIZE = 12


def plot_method_totals(coverage: pd.DataFrame) -> Figure:
    summary = pd.read_csv(
        RESULTS_DIR / "methods_comparison" / "statistics" / "performance_summary.tsv",
        sep="\t",
    )
    summary = summary.set_index(summary["Method"].map(UPSET_METHODS))
    coverage = coverage.join(
        summary[["DeLong_Top2_Tests", "Best_Count_DeLong_Significant"]], how="left"
    )
    if coverage.isna().any().any():
        raise ValueError("performance_summary.tsv is missing a method.")
    coverage = coverage.astype(int).sort_values(
        "Significant pairs", ascending=False, kind="stable"
    )
    n = len(coverage)
    rows = range(n)
    reach = coverage["Significant pairs"].max() * 1.35
    margin, plot_width, gap = 0.15, 3.9, 0.14
    width = margin + plot_width + gap + TOTALS_TABLE_WIDTH + 0.1
    height = PAIRWISE_ROW_HEIGHT * n + 1.05
    with plt.rc_context(PAIRWISE_STYLE):
        fig = plt.figure(figsize=(width, height))
        ax = fig.add_axes(
            (
                margin / width,
                0.6 / height,
                plot_width / width,
                PAIRWISE_ROW_HEIGHT * n / height,
            )
        )
        tracks = ax.barh(rows, reach, color="#F3F5F6", height=PAIRWISE_BAR_HEIGHT)
        bars = ax.barh(
            rows,
            coverage["Significant pairs"],
            color=[METHOD_COLORS[method] for method in coverage.index],
            height=PAIRWISE_BAR_HEIGHT,
        )
        for row, (_, counts) in zip(rows, coverage.iterrows()):
            ax.annotate(
                f"{counts['Significant pairs']:,} ({counts['Tested pairs']:,})",
                xy=(counts["Significant pairs"], row),
                xytext=(-5, 0),
                textcoords="offset points",
                va="center",
                ha="right",
            )
        ax.axvline(0, color="#45545D", linewidth=0.8, zorder=3)
        ax.set_xlim(reach, 0)
        ax.set_ylim(n - 0.5, -0.5)
        ax.set_yticks([])
        ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        ax.set_xlabel("Significant dataset-TF pairs (tested pairs)")
        ax.spines[["top", "right", "left"]].set_visible(False)
        round_bar_ends(ax, tracks, "both")
        round_bar_ends(ax, bars, "left")

        table = blended_transform_factory(fig.transFigure, ax.transData)
        start = (margin + plot_width + gap) / width
        columns = [start + right / width for _, _, right in TOTALS_TABLE]
        end = start + TOTALS_TABLE_WIDTH / width

        def rule(y, color):
            fig.add_artist(
                Line2D([start, end], [y, y], transform=table, color=color, lw=0.8)
            )

        for row, (method, counts) in zip(rows, coverage.iterrows()):
            weight = "bold" if row == 0 else "normal"
            fig.text(
                start,
                row,
                method,
                transform=table,
                va="center",
                fontsize=TOTALS_FONT_SIZE,
                fontweight=weight,
            )
            for x, (_, column, _) in zip(columns, TOTALS_TABLE):
                fig.text(
                    x,
                    row,
                    f"{counts[column]:,}",
                    transform=table,
                    ha="right",
                    va="center",
                    fontsize=TOTALS_FONT_SIZE,
                    fontweight=weight,
                )
            if row < n - 1:
                rule(row + 0.5, "#E6EAED")
        header = -0.5 - 0.1 / PAIRWISE_ROW_HEIGHT
        baseline = header - 0.04 / PAIRWISE_ROW_HEIGHT
        for x, label, ha in [(start, "Method", "left")] + [
            (x, label, "right") for x, (label, _, _) in zip(columns, TOTALS_TABLE)
        ]:
            fig.text(
                x,
                baseline,
                label,
                transform=table,
                ha=ha,
                va="baseline",
                fontsize=TOTALS_FONT_SIZE,
                color="#45545D",
                linespacing=0.9,
            )
        rule(header, "#9AA4AA")
        rule(n - 0.5, "#9AA4AA")
        fig.text(
            start,
            n - 0.5 + 0.09 / PAIRWISE_ROW_HEIGHT,
            "DeLong tests: TFs where the method ranks first by AUROC.\n"
            "DeLong significant: better than the runner-up, BH ≤ 0.1.",
            transform=table,
            va="top",
            fontsize=11,
            color="#45545D",
            linespacing=0.9,
        )
        fig.text(
            margin / width,
            baseline,
            "Significant dataset-TF pairs per method",
            transform=table,
            va="baseline",
            fontsize=12,
        )
        SUMMARY_DIR.mkdir(parents=True, exist_ok=True)
        output = SUMMARY_DIR / "methods_significant_pairs_available.svg"
        fig.savefig(output, dpi=300, facecolor="white")
    plt.close(fig)
    print(f"Saved: {output}")
    return fig


def significant_pair_sets(
    analysis: str, group_col: str, groups: dict, mwu_filename: str = "mwu_tests.tsv"
) -> dict[str, set[str]]:
    path = RESULTS_DIR / f"{analysis}_comparison" / "statistics" / mwu_filename
    frame = read_mwu_pairs(path, group_col).dropna(
        subset=["Dataset", "TF", group_col, "Adjusted_P_Value"]
    )
    significant = frame.loc[
        as_bool(frame[SIGNIFICANT_COL])
        & frame["Adjusted_P_Value"].le(ALPHA_FDR)
        & frame[group_col].isin(groups)
    ]
    pairs = significant["Dataset"].astype(str) + " | " + significant["TF"].astype(str)
    return {
        settings["label"]: set(pairs[significant[group_col].eq(key)])
        for key, settings in groups.items()
    }


def plot_venn4(sets: dict[str, set[str]], groups: dict, output_name: str):
    from venn import venn

    counts = pd.DataFrame(
        {
            "Set": list(sets),
            "Significant_Dataset_TF_Pairs": [len(values) for values in sets.values()],
        }
    )
    union = set.union(*sets.values()) if sets else set()
    shared = set.intersection(*sets.values()) if sets else set()
    print(f"{len(union):,} unique pairs; {len(shared):,} shared by all sets.")

    with plt.rc_context(SUMMARY_STYLE):
        fig, ax = plt.subplots(figsize=VENN_FIGURE_SIZE, facecolor="white")
        venn(
            sets,
            cmap=[settings["color"] for settings in groups.values()],
            alpha=VENN_ALPHA,
            fontsize=18,
            legend_loc="upper right",
            ax=ax,
        )
        for ellipse in list(ax.patches):
            border = copy(ellipse)
            border.set(
                facecolor="none", edgecolor="white", linewidth=2, alpha=0.5, zorder=2
            )
            ax.add_patch(border)
        ax.set_facecolor("white")
        for text in ax.texts:
            text.set(color="#1F2933", fontweight="medium", fontsize=22)

        SUMMARY_DIR.mkdir(parents=True, exist_ok=True)
        svg_path = (SUMMARY_DIR / output_name).with_suffix(".svg")
        fig.savefig(svg_path, bbox_inches="tight", pad_inches=0.1)
    plt.close(fig)
    print(f"Saved: {svg_path}")
    return fig, counts, shared


PAIRWISE_FIGURES = {
    "methods": (
        "Method",
        "z-aggregate against each method",
        {method_label(name): style for name, style in METHOD_STYLES.items()},
    ),
    "weights": ("Weight", "Uniform weights against each weight", VENN_WEIGHTS),
}
PAIRWISE_STYLE = {
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.edgecolor": "#9AA4AA",
    "axes.linewidth": 0.7,
    "xtick.labelsize": 10,
    "ytick.labelsize": 11,
    "xtick.color": "#45545D",
    "text.color": "#263238",
    "svg.fonttype": "none",
    "savefig.bbox": "tight",
}
PAIRWISE_BAR_HEIGHT = 0.675
PAIRWISE_ROW_HEIGHT = 0.355


def round_bar_ends(ax, bars, side: str, radius_points: float = 3.5) -> None:
    radius = radius_points * ax.figure.dpi / 72
    for bar in bars:
        transform = bar.get_data_transform()
        (x0, y0), (x1, y1) = transform.transform(bar.get_bbox().get_points())
        left, right = min(x0, x1), max(x0, x1)
        bottom, top = min(y0, y1), max(y0, y1)
        if right - left == 0 or top - bottom == 0:
            continue
        if side == "top":
            size = min(radius, (right - left) / 2, top - bottom)
            bottom -= 3 * size
        else:
            size = min(radius, (top - bottom) / 2)
            if side != "both":
                size = min(size, right - left)
            if side == "right":
                left -= 3 * size
            elif side == "left":
                right += 3 * size
        box = FancyBboxPatch(
            (left, bottom),
            right - left,
            top - bottom,
            boxstyle=f"round,pad=0,rounding_size={size}",
        )
        bar.set_clip_path(box.get_path().transformed(transform.inverted()), transform)


def plot_pairwise_wins(analysis: str) -> Figure:
    column, title, styles = PAIRWISE_FIGURES[analysis]
    out_dir = PAIRWISE_DIRS[analysis]
    frame = pd.read_csv(out_dir / "pairwise_summary.tsv", sep="\t")
    reference = str(frame["Reference"].iloc[0])
    frame = frame.set_index(column)
    green = styles[reference]["color"]
    reach = max(frame[["Reference_Better", "Compared_Better"]].to_numpy().max(), 1)
    reach *= 1.25
    rows = range(len(frame))
    with plt.rc_context(PAIRWISE_STYLE):
        height = PAIRWISE_ROW_HEIGHT * len(frame) + 0.9
        left, plot_width, width = 1.32, 4.46, 5.96
        fig, ax = plt.subplots(figsize=(width, height))
        fig.subplots_adjust(
            left=left / width,
            right=(left + plot_width) / width,
            bottom=0.6 / height,
            top=1 - 0.3 / height,
        )
        tracks = ax.barh(
            rows, 2 * reach, left=-reach, color="#F3F5F6", height=PAIRWISE_BAR_HEIGHT
        )
        wins = ax.barh(
            rows, frame["Reference_Better"], color=green, height=PAIRWISE_BAR_HEIGHT
        )
        losses = ax.barh(
            rows,
            -frame["Compared_Better"],
            color=[styles[option]["color"] for option in frame.index],
            height=PAIRWISE_BAR_HEIGHT,
        )
        for row, (_, counts) in zip(rows, frame.iterrows()):
            ax.annotate(
                f"{counts['Reference_Better']}",
                xy=(counts["Reference_Better"], row),
                xytext=(5, 0),
                textcoords="offset points",
                va="center",
            )
            ax.annotate(
                f"{counts['Compared_Better']}",
                xy=(-counts["Compared_Better"], row),
                xytext=(-5, 0),
                textcoords="offset points",
                va="center",
                ha="right",
            )
        ax.axvline(0, color="#45545D", linewidth=0.8, zorder=3)
        ax.set_xlim(-reach, reach)
        ax.set_ylim(len(frame) - 0.5, -0.5)
        ax.set_yticks(rows, [f"vs {styles[option]['label']}" for option in frame.index])
        ax.tick_params(axis="y", length=0)
        ax.xaxis.set_major_formatter(lambda value, _: f"{abs(value):.0f}")
        ax.set_xlabel("Significant dataset-TF pairs", fontsize=10.5)
        for label, side, color in (
            ("← other better", -1, None),
            (f"{styles[reference]['label']} better →", 1, green),
        ):
            ax.annotate(
                label,
                xy=(0, 1.03),
                xycoords=("data", "axes fraction"),
                xytext=(12 * side, 0),
                textcoords="offset points",
                ha="left" if side > 0 else "right",
                fontsize=10,
                color=color,
            )
        ax.spines[["top", "right", "left"]].set_visible(False)
        round_bar_ends(ax, tracks, "both")
        round_bar_ends(ax, wins, "right")
        round_bar_ends(ax, losses, "left")
        for text, size, offset in (
            (title, 12, 40),
            (
                f"DeLong BH ≤ 0.1; pairs where either {column.lower()} is MWU-significant",
                10,
                25,
            ),
        ):
            ax.annotate(
                text,
                xy=(0.02, 1),
                xycoords=("figure fraction", "axes fraction"),
                xytext=(0, offset),
                textcoords="offset points",
                fontsize=size,
            )
        path = out_dir / "pairwise_wins.svg"
        fig.savefig(path, dpi=300, facecolor="white")
    plt.close(fig)
    print(f"Saved: {path}")
    return fig
