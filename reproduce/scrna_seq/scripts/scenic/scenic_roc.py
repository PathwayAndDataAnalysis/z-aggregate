from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import scenic_common as scenic

PLOT_SCRIPTS = Path(__file__).resolve().parents[1] / "plotting"
sys.path.insert(0, str(PLOT_SCRIPTS))

import roc_common as common  # noqa: E402

SAVE_FORMAT = "svg"
DPI = 300
ROC_LEGEND_ALPHA = 0.7
METRIC_COLUMNS = [
    "Dataset",
    "TF",
    "Method",
    "N_Pos",
    "N_Neg",
    "ROC_AUC",
    "AUCell_Module",
]


def plot_comparison(comparison):
    output_dir = scenic.result_directory(comparison, "roc")
    styles = scenic.comparison_methods(comparison)
    rows = []

    for dataset in scenic.DATASETS:
        print(f"\n{dataset}")
        conditions, scores, tfs = scenic.load_dataset(dataset, comparison)
        dataset_dir = output_dir / dataset
        common.make_plot_directories(dataset_dir)

        for tf, labels, matrix in scenic.iter_tf_comparisons(conditions, scores, tfs):
            y = (labels == tf).to_numpy(dtype=int)
            curves = common.compute_tf_curves(
                tf=tf,
                shared_cells=matrix.index,
                y_true=y,
                method_scores=scores,
                required_methods=styles,
                is_activation=scenic.DATASETS[dataset]["is_activation"],
            )

            common.plot_tf_curves(
                dataset,
                tf,
                curves,
                dataset_dir,
                styles,
                SAVE_FORMAT,
                DPI,
                roc_legend_alpha=ROC_LEGEND_ALPHA,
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

    metrics = pd.DataFrame(rows, columns=METRIC_COLUMNS)
    scenic.write_table(metrics, output_dir / "tf_curve_metrics.tsv")

    summary = metrics.groupby(["Dataset", "Method"], as_index=False).agg(
        N_TFs=("TF", "size"),
        Mean_ROC_AUC=("ROC_AUC", "mean"),
        SD_ROC_AUC=("ROC_AUC", "std"),
    )

    scenic.write_table(summary, output_dir / "dataset_performance_summary.tsv")

    print(f"Saved {len(metrics)} paired metric rows under {output_dir}")


def main():
    for comparison in scenic.COMPARISONS:
        plot_comparison(comparison)


if __name__ == "__main__":
    main()
