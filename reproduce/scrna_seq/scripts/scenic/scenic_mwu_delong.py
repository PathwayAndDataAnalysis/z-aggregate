from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import scenic_common as scenic

MWU_SCRIPTS = Path(__file__).resolve().parents[1] / "statistics"
sys.path.insert(0, str(MWU_SCRIPTS))

import mwu_delong_common as common  # noqa: E402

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
    "Top_Method",
    "Top_ROC_AUC",
    "Top_MWU_Adjusted_P_Value",
    "Top_MWU_Significant_FDR_BH",
    "Top_N_Cells",
    "Top_N_Pos",
    "Top_N_Control",
    "Second_Method",
    "Second_ROC_AUC",
    "Second_MWU_Adjusted_P_Value",
    "Second_MWU_Significant_FDR_BH",
    "AUC_Diff",
    "DeLong_Z",
    "DeLong_P_Value",
    "DeLong_P_Value_FDR_BH",
    "DeLong_Significant_FDR_BH",
]


def analyze_dataset(dataset, conditions, scores, tfs):
    params = {**scenic.DATASETS[dataset], "common_perturbed_tfs": tfs}
    mwu = common.compute_mwu_for_dataset(
        dataset,
        params,
        conditions,
        scores,
        groups=list(scores),
        group_col="Method",
        columns=MWU_COLS,
        alpha=MWU_ALPHA,
        min_pvalue=MIN_PVALUE,
    )

    delong = common.compute_delong_top2_for_dataset(
        dataset,
        params,
        conditions,
        scores,
        mwu,
        group_col="Method",
        empty_columns=DELONG_COLS,
    )

    return mwu, delong


def analyze_comparison(comparison):
    output_dir = scenic.result_directory(comparison, "statistics")
    all_mwu, all_delong = [], []

    for dataset in scenic.DATASETS:
        print(f"\n{dataset}")
        conditions, scores, tfs = scenic.load_dataset(dataset, comparison)
        mwu, delong = analyze_dataset(dataset, conditions, scores, tfs)
        all_mwu.append(mwu)
        all_delong.append(delong)

    mwu = (
        pd.concat(all_mwu, ignore_index=True)
        if all_mwu
        else pd.DataFrame(columns=MWU_COLS)
    )
    raw = (
        pd.concat(all_delong, ignore_index=True)
        if all_delong
        else pd.DataFrame(columns=DELONG_COLS)
    )
    delong = common.correct_delong_by_dataset(
        raw, columns=DELONG_COLS, alpha=DELONG_ALPHA
    )

    summary = common.make_performance_summary(
        mwu,
        delong,
        groups=list(scenic.comparison_methods(comparison)),
        group_col="Method",
    )

    scenic.write_table(mwu, output_dir / "mwu_tests.tsv")
    scenic.write_table(delong, output_dir / "delong_comparisons.tsv")
    scenic.write_table(summary, output_dir / "performance_summary.tsv")


def main():
    for comparison in scenic.COMPARISONS:
        analyze_comparison(comparison)


if __name__ == "__main__":
    main()
