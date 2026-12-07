from __future__ import annotations

import argparse
import gc
from pathlib import Path

import mwu_delong_common as common
import pandas as pd
from utility_functions import load_adata_files_with_params, save_tsv

ANALYSIS_DIR = Path(__file__).resolve().parents[2]

ADATA_DIR = ANALYSIS_DIR / "datasets"
SCORES_DIR = ANALYSIS_DIR / "scores"
OUT_DIR = ANALYSIS_DIR / "results" / "weights_comparison" / "statistics"

PRIOR_TYPE = "causalpath"
METHOD_NAME = "z-aggregate"

WEIGHTS = ["UNIFORM", "CORRELATION", "SPECIFICITY", "NONZERORATE"]

MWU_ALPHA = 0.1
DELONG_ALPHA = 0.1
MIN_PVALUE = 1e-300

MWU_COLS = [
    "Dataset",
    "TF",
    "Weight",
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
    "Top_Weight",
    "Top_ROC_AUC",
    "Top_MWU_Adjusted_P_Value",
    "Top_MWU_Significant_FDR_BH",
    "Top_N_Cells",
    "Top_N_Pos",
    "Top_N_Control",
    "Second_Weight",
    "Second_ROC_AUC",
    "Second_MWU_Adjusted_P_Value",
    "Second_MWU_Significant_FDR_BH",
    "AUC_Diff",
    "DeLong_Z",
    "DeLong_P_Value",
    "DeLong_P_Value_FDR_BH",
    "DeLong_Significant_FDR_BH",
]


def load_weight_scores(
    dataset_name: str,
    tf_list: list[str],
    weights: list[str],
) -> dict[str, pd.DataFrame] | None:
    score_dir = SCORES_DIR / dataset_name
    if not score_dir.exists():
        print(f"Skipping {dataset_name}: missing score directory {score_dir}")
        return None

    scores: dict[str, pd.DataFrame] = {}

    for weight in weights:
        path = score_dir / f"{dataset_name}_{METHOD_NAME}_{PRIOR_TYPE}_{weight}.parquet"

        if not path.exists():
            print(
                f"Skipping {dataset_name}: missing score file for {weight}: {path.name}"
            )
            return None

        scores[weight] = common.read_score_table(path, tf_list)

        print(f"  loaded {weight}: {path.name}")

    return scores


def load_dataset(
    dataset_name: str,
    params: dict,
    weights: list[str],
) -> tuple[pd.Series, dict[str, pd.DataFrame]] | None:
    adata_path = ADATA_DIR / f"{dataset_name}.h5ad"

    if not adata_path.exists():
        print(f"Skipping {dataset_name}: missing {adata_path}")
        return None

    adata = common.prepare_adata(adata_path)
    tf_list = list(params["common_perturbed_tfs"])

    weight_scores = load_weight_scores(dataset_name, tf_list, weights)
    if weight_scores is None:
        del adata
        gc.collect()
        return None

    shared_cells = adata.obs_names.copy()
    for df in weight_scores.values():
        shared_cells = shared_cells.intersection(df.index)

    if len(shared_cells) == 0:
        print(
            f"Skipping {dataset_name}: no shared cells across AnnData and score files"
        )
        del adata, weight_scores
        gc.collect()
        return None

    condition_clean = (
        adata.obs.loc[shared_cells, "condition_clean"].astype(str).str.strip()
    )

    for weight in weights:
        weight_scores[weight] = weight_scores[weight].loc[shared_cells, tf_list]

    return condition_clean, weight_scores


def main(argv=None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--weights", nargs="+", choices=WEIGHTS, default=WEIGHTS)
    args = parser.parse_args(argv)
    if len(args.weights) < 2 or len(set(args.weights)) != len(args.weights):
        parser.error("--weights must contain at least two distinct weights")

    adata_files_with_params = load_adata_files_with_params(PRIOR_TYPE)

    all_mwu: list[pd.DataFrame] = []
    all_delong_raw: list[pd.DataFrame] = []

    for dataset_name, params in adata_files_with_params.items():
        print(f"\n{'=' * 80}\n{dataset_name}\n{'=' * 80}")

        loaded = load_dataset(dataset_name, params, args.weights)
        if loaded is None:
            continue

        condition_clean, weight_scores = loaded

        mwu_df = common.compute_mwu_for_dataset(
            dataset_name=dataset_name,
            params=params,
            condition_clean=condition_clean,
            scores=weight_scores,
            groups=args.weights,
            group_col="Weight",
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
            scores=weight_scores,
            mwu_df=mwu_df,
            group_col="Weight",
        )

        if not delong_df.empty:
            all_delong_raw.append(delong_df)

        del condition_clean, weight_scores, mwu_df, delong_df
        gc.collect()

    if all_mwu:
        merged_mwu = pd.concat(all_mwu, ignore_index=True).sort_values(
            ["Dataset", "Weight", "Adjusted_P_Value", "P_Value"],
        )
    else:
        merged_mwu = pd.DataFrame(columns=MWU_COLS)

    save_tsv(merged_mwu, args.output_dir / "mwu_tests.tsv")

    if all_delong_raw:
        delong_raw = pd.concat(all_delong_raw, ignore_index=True)
        merged_delong = common.correct_delong_by_dataset(
            delong_raw, columns=DELONG_COLS, alpha=DELONG_ALPHA
        )
    else:
        merged_delong = pd.DataFrame(columns=DELONG_COLS)

    save_tsv(merged_delong, args.output_dir / "delong_comparisons.tsv")

    weight_summary = common.make_performance_summary(
        merged_mwu=merged_mwu,
        merged_delong=merged_delong,
        groups=args.weights,
        group_col="Weight",
    )

    save_tsv(weight_summary, args.output_dir / "performance_summary.tsv")


if __name__ == "__main__":
    main()
