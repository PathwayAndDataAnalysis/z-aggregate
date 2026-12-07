from __future__ import annotations

import re
import sys
from collections.abc import Collection
from pathlib import Path
from textwrap import fill

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
from matplotlib.ticker import FixedLocator, FormatStrFormatter
from sklearn.metrics import roc_auc_score, roc_curve

SCRIPTS_DIR = Path(__file__).resolve().parents[1]
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from benchmark_common import read_score_table  # noqa: E402
from utility_functions import (  # noqa: E402
    get_single_perturbation,
    normalize_index,
    preprocess_adata,
)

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


def load_score_table(path: Path, tfs: list[str]) -> pd.DataFrame:
    return read_score_table(path, tfs)


def sanitize_filename(text: str) -> str:
    text = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(text))
    text = re.sub(r"_+", "_", text).strip("_")
    return text


def load_processed_adata(dataset_name: str, dataset_dir: Path) -> sc.AnnData:
    dataset_path = dataset_dir / f"{dataset_name}.h5ad"
    adata = sc.read_h5ad(dataset_path)
    adata = preprocess_adata(adata, do_scale=False)

    adata.obs["condition_clean"] = adata.obs["perturbation"].apply(
        get_single_perturbation
    )
    adata = adata[adata.obs["condition_clean"].notna()].copy()
    adata.obs["condition_clean"] = adata.obs["condition_clean"].astype(str).str.strip()
    adata.obs_names = normalize_index(adata.obs_names)

    return adata


def compute_curves(
    y_true: np.ndarray,
    y_score: np.ndarray,
) -> dict:
    roc_auc = roc_auc_score(y_true, y_score)
    fpr, tpr, _ = roc_curve(y_true, y_score)

    return {
        "roc_auc": float(roc_auc),
        "fpr": fpr,
        "tpr": tpr,
        "n_pos": int((y_true == 1).sum()),
        "n_neg": int((y_true == 0).sum()),
    }


def get_available_methods(
    tf: str,
    selected_cells: pd.Index,
    positive_cells: pd.Index,
    method_scores: dict[str, pd.DataFrame],
    requested_methods: Collection[str],
    min_pos_cells: int,
    min_neg_cells: int,
) -> list[str]:
    positive = selected_cells.isin(positive_cells)
    available = []
    for name in requested_methods:
        scores = method_scores.get(name)
        if scores is None or tf not in scores.columns:
            continue

        values = pd.to_numeric(scores[tf].reindex(selected_cells), errors="coerce")
        finite = np.isfinite(values.to_numpy(dtype=float))
        if (finite & positive).sum() < min_pos_cells:
            continue
        if (finite & ~positive).sum() < min_neg_cells:
            continue

        available.append(name)

    return available


def get_shared_cells(
    tf: str,
    selected_cells: pd.Index,
    method_scores: dict[str, pd.DataFrame],
    required_methods: Collection[str],
) -> pd.Index:
    shared_cells = selected_cells.copy()

    for method_name in required_methods:
        score_df = method_scores[method_name]

        if tf not in score_df.columns:
            return pd.Index([])

        method_valid_cells = score_df.index[
            score_df.index.isin(selected_cells)
            & np.isfinite(pd.to_numeric(score_df[tf], errors="coerce"))
        ]

        shared_cells = shared_cells.intersection(method_valid_cells)

    return shared_cells


def compute_tf_curves(
    tf: str,
    shared_cells: pd.Index,
    y_true: np.ndarray,
    method_scores: dict[str, pd.DataFrame],
    required_methods: Collection[str],
    is_activation: bool,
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


def make_plot_directories(dataset_plot_dir: Path) -> None:
    dataset_plot_dir.mkdir(parents=True, exist_ok=True)


def plot_tf_curves(
    dataset_name: str,
    tf: str,
    curves_by_method: dict[str, dict],
    dataset_plot_dir: Path,
    styles: dict[str, dict[str, str]],
    save_format: str,
    dpi: int,
    *,
    roc_legend_alpha: float = 0.7,
) -> None:
    dataset_label = fill(dataset_name, width=48)
    tf_file = sanitize_filename(tf)

    with plt.rc_context(PLOT_STYLE):
        fig, ax = plt.subplots(figsize=FIGURE_SIZE)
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
                framealpha=roc_legend_alpha,
                fontsize=8,
                handlelength=2.4,
                handletextpad=0.6,
                labelspacing=0.7,
                borderpad=0.5,
            )

            output = dataset_plot_dir / f"{tf_file}_roc.{save_format}"
            fig.savefig(output, dpi=dpi, bbox_inches="tight", pad_inches=0.06)
        finally:
            plt.close(fig)
