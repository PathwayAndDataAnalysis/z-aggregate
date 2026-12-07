from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import pandas as pd
import roc_common as common
from benchmark_common import (
    ANALYSIS_DIR,
    METHODS,
    PRIOR_TYPE,
    WEIGHT_TYPE,
    method_label,
    select_datasets,
    write_table,
)
from tqdm.auto import tqdm
from utility_functions import (
    load_adata_files_with_params,
)

warnings.filterwarnings("ignore", category=FutureWarning)

DATASET_DIR = ANALYSIS_DIR / "datasets"
BASE_RESULT_DIR = ANALYSIS_DIR / "scores"
RESULTS_DIR = ANALYSIS_DIR / "results"

METHOD_STYLES: dict[str, dict[str, str]] = {
    f"z-aggregate_{WEIGHT_TYPE}": {"label": "z-aggregate", "color": "#009E73"},
    f"viper_{WEIGHT_TYPE}": {"label": "VIPER", "color": "#D55E00"},
    f"ulm_{WEIGHT_TYPE}": {"label": "ULM", "color": "#0072B2"},
    f"zscore_{WEIGHT_TYPE}": {"label": "zscore", "color": "#CC79A7"},
    f"AUCELL_positive_{WEIGHT_TYPE}": {"label": "AUCell(+)", "color": "#9467BD"},
    f"AUCELL_negative_{WEIGHT_TYPE}": {"label": "AUCell(-)", "color": "#E69F00"},
}

MIN_POS_CELLS = 2
MIN_NEG_CELLS = 2
SAVE_FORMAT = "svg"  # svg, pdf, or png
DPI = 300


def load_method_scores(
    dataset_name: str,
    common_tfs: list[str],
    methods: dict[str, dict[str, str]],
) -> dict[str, pd.DataFrame]:
    output_dir = BASE_RESULT_DIR / dataset_name
    method_scores: dict[str, pd.DataFrame] = {}

    for method_key in methods:
        method_name = method_key.removesuffix(f"_{WEIGHT_TYPE}")
        path = (
            output_dir
            / f"{dataset_name}_{method_name}_{PRIOR_TYPE}_{WEIGHT_TYPE}.parquet"
        )
        if not path.is_file():
            print(f"Unavailable {dataset_name} | {method_name}: missing {path.name}")
            method_scores[method_key] = pd.DataFrame(columns=common_tfs, dtype=float)
            continue

        method_scores[method_key] = common.load_score_table(path, common_tfs)

    return method_scores


def evaluate_tf(
    tf: str,
    dataset_name: str,
    is_activation: bool,
    condition_clean: pd.Series,
    control_cells: pd.Index,
    method_scores: dict[str, pd.DataFrame],
    dataset_plot_dir: Path,
    methods: dict[str, dict[str, str]],
) -> list[dict]:
    rows: list[dict] = []

    try:
        marked_cells = pd.Index(condition_clean.index[condition_clean == tf])
        if len(marked_cells) < MIN_POS_CELLS:
            return rows

        selected_cells = marked_cells.append(control_cells)
        available_names = common.get_available_methods(
            tf=tf,
            selected_cells=selected_cells,
            positive_cells=marked_cells,
            method_scores=method_scores,
            requested_methods=methods,
            min_pos_cells=MIN_POS_CELLS,
            min_neg_cells=MIN_NEG_CELLS,
        )
        if not available_names:
            return rows

        available_methods = {name: methods[name] for name in available_names}
        shared_cells = common.get_shared_cells(
            tf=tf,
            selected_cells=selected_cells,
            method_scores=method_scores,
            required_methods=available_methods,
        )

        if shared_cells.empty:
            return rows

        y_true = shared_cells.isin(marked_cells).astype(int)

        if (y_true == 1).sum() < MIN_POS_CELLS or (y_true == 0).sum() < MIN_NEG_CELLS:
            return rows

        curves_by_method = common.compute_tf_curves(
            tf=tf,
            shared_cells=shared_cells,
            y_true=y_true,
            method_scores=method_scores,
            required_methods=available_methods,
            is_activation=is_activation,
        )

        if len(curves_by_method) != len(available_methods):
            return rows

        common.plot_tf_curves(
            dataset_name=dataset_name,
            tf=tf,
            curves_by_method=curves_by_method,
            dataset_plot_dir=dataset_plot_dir,
            styles=available_methods,
            save_format=SAVE_FORMAT,
            dpi=DPI,
        )

        for method_name, metrics in curves_by_method.items():
            rows.append(
                {
                    "Dataset": dataset_name,
                    "TF": tf,
                    "Method": method_name,
                    "Method_Label": method_label(method_name),
                    "N_Pos": metrics["n_pos"],
                    "N_Neg": metrics["n_neg"],
                    "ROC_AUC": metrics["roc_auc"],
                    "Plotted_Methods": ";".join(curves_by_method),
                    "Omitted_Methods": ";".join(
                        name for name in methods if name not in curves_by_method
                    ),
                    "N_Plotted_Methods": len(curves_by_method),
                }
            )

    except Exception as err:
        raise RuntimeError(f"ROC failed for {dataset_name} | {tf}") from err

    return rows


def run_analysis(datasets: list[str] | None = None) -> None:
    methods = METHOD_STYLES

    output_plot_dir = RESULTS_DIR / "methods_comparison" / "roc"
    output_plot_dir.mkdir(parents=True, exist_ok=True)
    print(f"\nSix-method comparison: {', '.join(method_label(m) for m in METHODS)}")

    adata_files_with_params = select_datasets(
        load_adata_files_with_params(PRIOR_TYPE), datasets
    )

    all_rows: list[dict] = []

    for dataset_name, params in adata_files_with_params.items():
        dataset_path = DATASET_DIR / f"{dataset_name}.h5ad"

        if not dataset_path.is_file():
            print(f"Skipping {dataset_name}: missing {dataset_path}")
            continue

        is_activation = params["is_activation"]
        common_tfs = params["common_perturbed_tfs"]

        print(f"\n{'=' * 60}\nProcessing {dataset_name}\n{'=' * 60}")

        adata = common.load_processed_adata(dataset_name, DATASET_DIR)
        condition_clean = adata.obs["condition_clean"]
        control_cells = pd.Index(condition_clean.index[condition_clean == "control"])

        method_scores = load_method_scores(
            dataset_name=dataset_name, common_tfs=common_tfs, methods=methods
        )
        print("Loaded methods:", sorted(method_scores.keys()))

        dataset_plot_dir = output_plot_dir / dataset_name
        common.make_plot_directories(dataset_plot_dir)

        for tf in tqdm(common_tfs, desc=f"Plotting TF curves for {dataset_name}"):
            all_rows.extend(
                evaluate_tf(
                    tf=tf,
                    dataset_name=dataset_name,
                    is_activation=is_activation,
                    condition_clean=condition_clean,
                    control_cells=control_cells,
                    method_scores=method_scores,
                    dataset_plot_dir=dataset_plot_dir,
                    methods=methods,
                )
            )

    metrics = pd.DataFrame(
        all_rows,
        columns=[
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
    )
    out_file = output_plot_dir / f"tf_curve_metrics_{PRIOR_TYPE}_{WEIGHT_TYPE}.tsv"
    write_table(metrics, out_file, announce=False)
    print(f"\nSaved summary metrics: {out_file}")

    print(f"\nPlots saved under: {output_plot_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--datasets", nargs="+", help="Optional dataset names from the common-TF table."
    )
    args = parser.parse_args()

    run_analysis(args.datasets)


if __name__ == "__main__":
    main()
