from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from benchmark_common import ANALYSIS_DIR, METHODS, method_label
from utility_functions import save_tsv

TABLE_KEYS = ["Dataset", "TF"]
MWU_METRICS = {
    "P_Value": "MWU-pvalue",
    "Adjusted_P_Value": "MWU-adjusted-pvalue",
    "ROC_AUC": "ROC-AUC",
}
METHOD_NAMES = {method_label(name): method_label(name) for name in METHODS}
WEIGHT_NAMES = {
    "CORRELATION": "correlation",
    "NONZERORATE": "nonzero-rate",
    "SPECIFICITY": "specificity",
    "UNIFORM": "uniform",
}
PRIOR_NAMES = {
    "causalpath": "CausalPath",
    "collectri": "CollecTRI",
    "dorothea": "DoRothEA",
    "ensemble": "Ensemble",
}


def require_unique(table, keys, source):
    if table[keys].isna().any().any():
        raise ValueError(f"Missing comparison keys in {source}")
    if table.duplicated(keys).any():
        raise ValueError(f"Duplicate comparison keys in {source}")


def parse_significance(value):
    if pd.isna(value):
        return False
    if value in (True, "True", "true"):
        return True
    if value in (False, "False", "false"):
        return False
    raise ValueError(f"Invalid significance flag: {value!r}")


def build_mwu_metrics(mwu_path, variant_column, variant_names):
    mwu_metrics = pd.read_csv(mwu_path, sep="\t").reindex(
        columns=[*TABLE_KEYS, variant_column, *MWU_METRICS]
    )
    require_unique(mwu_metrics, [*TABLE_KEYS, variant_column], str(mwu_path))

    ordered_columns = [
        (metric, variant) for variant in variant_names for metric in MWU_METRICS
    ]
    values = (
        mwu_metrics[mwu_metrics[variant_column].isin(variant_names)]
        .set_index([*TABLE_KEYS, variant_column])[list(MWU_METRICS)]
        .unstack(variant_column)
        .reindex(columns=pd.MultiIndex.from_tuples(ordered_columns))
    )
    values.columns = [
        f"{variant_names[variant]}_{MWU_METRICS[metric]}"
        for metric, variant in values.columns
    ]

    return values


def build_delong_summary(delong_path, variant_column, variant_names, block_name=None):
    prefix = f"{block_name}_" if block_name is not None else ""
    top_column = f"Top_{variant_column}"
    second_column = f"Second_{variant_column}"
    pair_column = f"{prefix}Top, Second"
    columns = [
        *TABLE_KEYS,
        top_column,
        second_column,
        "DeLong_P_Value",
        "DeLong_P_Value_FDR_BH",
        "DeLong_Significant_FDR_BH",
    ]
    if block_name is not None:
        columns.append("Comparison_Type")

    summary = pd.read_csv(delong_path, sep="\t")[columns].copy()
    require_unique(summary, TABLE_KEYS, str(delong_path))

    top_variant = summary[top_column].map(variant_names)
    second_variant = summary[second_column].map(variant_names)
    pair = top_variant + ", " + second_variant
    significant = summary["DeLong_Significant_FDR_BH"].map(parse_significance)
    winner_column = f"{prefix}Winner"

    if block_name is None:
        summary[pair_column] = pair
        summary[winner_column] = top_variant.where(significant)
    else:
        summary[pair_column] = top_variant.where(second_variant.isna(), pair)
        summary[winner_column] = pd.NA
        winner_mask = significant | summary["Comparison_Type"].eq(
            "single_available_significant"
        )
        summary.loc[winner_mask, winner_column] = top_variant[winner_mask]

    return summary.rename(
        columns={
            "DeLong_P_Value": f"{prefix}DeLongs-pvalue",
            "DeLong_P_Value_FDR_BH": f"{prefix}DeLongs-adjusted-pvalue",
        }
    )[
        [
            *TABLE_KEYS,
            pair_column,
            f"{prefix}DeLongs-pvalue",
            f"{prefix}DeLongs-adjusted-pvalue",
            winner_column,
        ]
    ]


def build_supplementary_table(mwu_path, delong_path, variant_column, variant_names):
    values = build_mwu_metrics(mwu_path, variant_column, variant_names)
    summary = build_delong_summary(delong_path, variant_column, variant_names)

    return values.reset_index().merge(
        summary, on=TABLE_KEYS, how="left", validate="one_to_one"
    )


def sort_supplementary_table(table):
    return table.sort_values(["TF", "Dataset"], kind="stable").reset_index(drop=True)


def build_priors_supplementary_table(mwu_path, best3_delong_path, best4_delong_path):
    result = build_mwu_metrics(mwu_path, "Prior", PRIOR_NAMES).reset_index()
    for block_name, delong_path in (
        ("Best3", best3_delong_path),
        ("Best4", best4_delong_path),
    ):
        summary = build_delong_summary(
            delong_path,
            "Prior",
            PRIOR_NAMES,
            block_name=block_name,
        )
        result = result.merge(summary, on=TABLE_KEYS, how="left", validate="one_to_one")

    return result


def create_tables(results_dir, output_dir, analyses):
    tables = {}
    for table_number, (analysis, variant_column, variant_names) in enumerate(
        (
            ("methods", "Method", METHOD_NAMES),
            ("weights", "Weight", WEIGHT_NAMES),
        ),
        start=1,
    ):
        if analysis not in analyses:
            continue

        directory = results_dir / f"{analysis}_comparison" / "statistics"
        tables[f"Table-S{table_number}_{analysis}_comparison.tsv"] = (
            build_supplementary_table(
                directory / "mwu_tests.tsv",
                directory / "delong_comparisons.tsv",
                variant_column,
                variant_names,
            )
        )

    if "priors" in analyses:
        directory = results_dir / "priors_comparison" / "statistics"
        for table_number, tf_set in enumerate(["available_tfs", "common_tfs"], start=3):
            tables[f"Table-S{table_number}_priors_comparison_{tf_set}.tsv"] = (
                build_priors_supplementary_table(
                    directory / f"mwu_tests_{tf_set}.tsv",
                    directory / f"delong_comparisons_without_ensemble_{tf_set}.tsv",
                    directory / f"delong_comparisons_with_ensemble_{tf_set}.tsv",
                )
            )

    for filename, table in tables.items():
        table = sort_supplementary_table(table)
        save_tsv(table, output_dir / filename)
        tables[filename] = table

    return tables


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=ANALYSIS_DIR / "results")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--analyses",
        nargs="+",
        choices=["methods", "weights", "priors"],
        default=["methods", "weights", "priors"],
    )
    args = parser.parse_args(argv)

    create_tables(
        args.results_dir,
        args.output_dir or args.results_dir / "supplementary",
        args.analyses,
    )


if __name__ == "__main__":
    main()
