from __future__ import annotations

import argparse
import gc

import mwu_delong_common as common
import pandas as pd
from benchmark_common import (
    ANALYSIS_DIR,
    METHODS,
    PRIOR_TYPE,
    WEIGHT_TYPE,
    method_label,
    select_datasets,
    write_table,
)
from utility_functions import load_adata_files_with_params

ADATA_DIR = ANALYSIS_DIR / "datasets"
SCORES_DIR = ANALYSIS_DIR / "scores"
RESULTS_DIR = ANALYSIS_DIR / "results"

MWU_ALPHA = 0.1
DELONG_ALPHA = 0.1
MIN_PVALUE = 1e-300

MWU_COLS = [
    "Dataset",
    "TF",
    "Method",
    "N_Pert",
    "N_Control",
    "U_Stat",
    "MWU_AUC_Effect",
    "ROC_AUC",
    "P_Value",
    "Adjusted_P_Value",
    "Significant_FDR_BH",
    "Mean_Diff",
    "Score",
]

DELONG_COLS = [
    "Dataset",
    "TF",
    "DeLong_Unavailable_Methods",
    "Top_Method",
    "Top_ROC_AUC",
    "Top_MWU_Adjusted_P_Value",
    "Top_MWU_Significant_FDR_BH",
    "Top_N_Cells",
    "Top_N_Pos",
    "Top_N_Control",
    "Second_Method",
    "Second_ROC_AUC",
    "Second_Method_Rank",
    "AUCell_RunnerUp_Skipped",
    "Skipped_Method",
    "Skipped_ROC_AUC",
    "Second_MWU_Adjusted_P_Value",
    "Second_MWU_Significant_FDR_BH",
    "AUC_Diff",
    "DeLong_Z",
    "DeLong_P_Value",
    "DeLong_P_Value_FDR_BH",
    "DeLong_Significant_FDR_BH",
]


def load_method_scores(
    dataset_name: str,
    tf_list: list[str],
    methods: list[str],
) -> dict[str, pd.DataFrame] | None:
    score_dir = SCORES_DIR / dataset_name

    if not score_dir.exists():
        print(f"Skipping {dataset_name}: missing score directory {score_dir}")
        return None

    scores: dict[str, pd.DataFrame] = {}
    for method_name in methods:
        filename = f"{dataset_name}_{method_name}_{PRIOR_TYPE}_{WEIGHT_TYPE}.parquet"
        path = score_dir / filename

        if not path.exists():
            print(f"Unavailable {dataset_name} | {method_name}: missing {filename}")
            scores[method_name] = pd.DataFrame(columns=tf_list, dtype=float)
            continue

        scores[method_name] = common.read_score_table(path, tf_list)
        print(f"  loaded {method_name}: {path.name}")

    return scores


def load_dataset(
    dataset_name: str,
    params: dict,
    methods: list[str],
) -> tuple[pd.Series, dict[str, pd.DataFrame]] | None:
    adata_path = ADATA_DIR / f"{dataset_name}.h5ad"
    if not adata_path.exists():
        print(f"Skipping {dataset_name}: missing {adata_path}")
        return None

    adata = common.prepare_adata(adata_path)
    tf_list = list(params["common_perturbed_tfs"])
    method_scores = load_method_scores(dataset_name, tf_list, methods)
    if method_scores is None:
        del adata
        gc.collect()
        return None

    condition_clean = adata.obs["condition_clean"].astype(str).str.strip()

    for method_name in methods:
        method_cells = condition_clean.index.intersection(
            method_scores[method_name].index, sort=False
        )
        method_scores[method_name] = method_scores[method_name].reindex(
            index=method_cells, columns=tf_list
        )

    return condition_clean, method_scores


def run_analysis(datasets: list[str] | None = None) -> None:
    methods = METHODS
    out_dir = RESULTS_DIR / "methods_comparison" / "statistics"
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"\nSix-method comparison: {', '.join(method_label(m) for m in methods)}")
    adata_files_with_params = select_datasets(
        load_adata_files_with_params(PRIOR_TYPE), datasets
    )

    all_mwu: list[pd.DataFrame] = []
    all_delong_raw: list[pd.DataFrame] = []

    for dataset_name, params in adata_files_with_params.items():
        print(f"\n{'=' * 80}\n{dataset_name}\n{'=' * 80}")
        loaded = load_dataset(dataset_name, params, methods)
        if loaded is None:
            continue

        condition_clean, method_scores = loaded
        mwu_df = common.compute_mwu_for_dataset(
            dataset_name=dataset_name,
            params=params,
            condition_clean=condition_clean,
            scores=method_scores,
            groups=methods,
            group_col="Method",
            columns=MWU_COLS,
            alpha=MWU_ALPHA,
            min_pvalue=MIN_PVALUE,
        )

        if not mwu_df.empty:
            all_mwu.append(mwu_df)

        delong_df = common.compute_delong_top2_for_dataset(
            dataset_name=dataset_name,
            params=params,
            condition_clean=condition_clean,
            scores=method_scores,
            mwu_df=mwu_df,
            group_col="Method",
            available_methods=True,
            empty_columns=[
                col for col in DELONG_COLS if col != "DeLong_P_Value_FDR_BH"
            ],
        )

        if not delong_df.empty:
            all_delong_raw.append(delong_df)

        del condition_clean, method_scores, mwu_df, delong_df
        gc.collect()

    if all_mwu:
        merged_mwu = pd.concat(all_mwu, ignore_index=True).sort_values(
            ["Dataset", "Method", "Adjusted_P_Value", "P_Value"],
        )
    else:
        merged_mwu = pd.DataFrame(columns=MWU_COLS)

    write_table(merged_mwu, out_dir / "mwu_tests.tsv")

    if all_delong_raw:
        delong_raw = pd.concat(all_delong_raw, ignore_index=True)
        merged_delong = common.correct_delong_by_dataset(
            delong_raw, columns=DELONG_COLS, alpha=DELONG_ALPHA
        )
    else:
        merged_delong = pd.DataFrame(columns=DELONG_COLS)

    write_table(merged_delong, out_dir / "delong_comparisons.tsv")

    method_summary = common.make_performance_summary(
        merged_mwu=merged_mwu,
        merged_delong=merged_delong,
        groups=methods,
        group_col="Method",
    )
    write_table(method_summary, out_dir / "performance_summary.tsv")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--datasets", nargs="+", help="Optional dataset names from the common-TF table."
    )
    args = parser.parse_args()

    run_analysis(args.datasets)


if __name__ == "__main__":
    main()
