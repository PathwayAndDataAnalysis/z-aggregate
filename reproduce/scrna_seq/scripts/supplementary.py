from typing import NamedTuple

import pandas as pd
from common import (
    METHODS,
    PAIRWISE_DIRS,
    PRIOR_LABELS,
    RESULTS_DIR,
    WEIGHT_LABELS,
    method_label,
    save_tsv,
)

SUPPLEMENTARY_DIR = RESULTS_DIR / "supplementary"
TABLE_KEYS = ["Dataset", "TF"]
MWU_METRICS = {
    "P_Value": "MWU-pvalue",
    "Adjusted_P_Value": "MWU-adjusted-pvalue",
    "ROC_AUC": "ROC-AUC",
}
METHOD_NAMES = {method_label(name): method_label(name) for name in METHODS}
WEIGHT_NAMES = {weight: WEIGHT_LABELS[weight] for weight in sorted(WEIGHT_LABELS)}


class PairwiseTables(NamedTuple):
    """Tables S<number>.1, S<number>.2, ... of one pairwise analysis."""

    number: str
    analysis: str
    column: str
    reference: str
    alternatives: dict[str, tuple[str, str]]


PAIRWISE_TABLES = [
    PairwiseTables(
        "1",
        "methods",
        "Method",
        "z_aggregate",
        {method_label(m): (method_label(m), m.lower()) for m in METHODS[1:]},
    ),
    PairwiseTables(
        "5",
        "weights",
        "Weight",
        "uniform",
        {
            "CORRELATION": ("Correlation", "correlation"),
            "SPECIFICITY": ("Specificity", "specificity"),
            "NONZERORATE": ("NonzeroRate", "nonzerorate"),
        },
    ),
]


def require_unique(table, keys, source) -> None:
    if table[keys].isna().any().any():
        raise ValueError(f"Missing comparison keys in {source}")
    if table.duplicated(keys).any():
        raise ValueError(f"Duplicate comparison keys in {source}")


def parse_significance(value) -> bool:
    if pd.isna(value):
        return False
    if value in (True, "True", "true"):
        return True
    if value in (False, "False", "false"):
        return False
    raise ValueError(f"Invalid significance flag: {value!r}")


def build_mwu_metrics(mwu_path, variant_column, variant_names) -> pd.DataFrame:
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


def build_comparison_table(analysis, variant_column, variant_names) -> pd.DataFrame:
    directory = RESULTS_DIR / f"{analysis}_comparison" / "statistics"
    values = build_mwu_metrics(
        directory / "mwu_tests.tsv", variant_column, variant_names
    )
    summary = build_delong_summary(
        directory / "delong_comparisons.tsv", variant_column, variant_names
    )
    return values.reset_index().merge(
        summary, on=TABLE_KEYS, how="left", validate="one_to_one"
    )


def build_priors_table(tf_set: str) -> pd.DataFrame:
    directory = RESULTS_DIR / "priors_comparison" / "statistics"
    result = build_mwu_metrics(
        directory / f"mwu_tests_{tf_set}.tsv", "Prior", PRIOR_LABELS
    ).reset_index()
    for block_name, ensemble in (("Best3", "without"), ("Best4", "with")):
        summary = build_delong_summary(
            directory / f"delong_comparisons_{ensemble}_ensemble_{tf_set}.tsv",
            "Prior",
            PRIOR_LABELS,
            block_name=block_name,
        )
        result = result.merge(summary, on=TABLE_KEYS, how="left", validate="one_to_one")
    return result


def winning_patterns(delong_path, top_column, winner_label) -> pd.DataFrame:
    results = pd.read_csv(delong_path, sep="\t")
    if results[["TF", "Dataset", top_column]].isna().any().any():
        raise ValueError(f"Missing TF, dataset, or winner in {delong_path}")
    if results.duplicated(["TF", "Dataset"]).any():
        raise ValueError(f"Duplicate TF-dataset pairs in {delong_path}")

    winners = results.loc[results["DeLong_Significant_FDR_BH"].eq(True)]
    patterns = winners.groupby("TF").agg(
        Winner=(top_column, "first"),
        Winner_Count=(top_column, "nunique"),
        Dataset_Count=("Dataset", "nunique"),
        Datasets=("Dataset", lambda names: "; ".join(sorted(names))),
    )
    patterns = patterns.loc[
        patterns["Winner_Count"].eq(1) & patterns["Dataset_Count"].ge(2)
    ].reset_index()
    patterns = patterns.sort_values(["Dataset_Count", "TF"], ascending=[False, True])
    patterns["Consistency"] = patterns["Dataset_Count"]
    patterns = patterns.rename(columns={"Winner": winner_label})
    return patterns[["TF", winner_label, "Consistency", "Datasets"]].reset_index(
        drop=True
    )


def pairwise_patterns(pairs, column, alternative, column_prefix, source):
    results = pairs.loc[pairs[column].eq(alternative)]
    if results.empty:
        raise ValueError(f"No {alternative} rows in {source}")
    if results.duplicated(["TF", "Dataset"]).any():
        raise ValueError(f"Duplicate TF-dataset pairs for {alternative} in {source}")
    reference = results["Reference"].iloc[0]

    significant = results.loc[results["DeLong_Significant_FDR_BH"].eq(True)].copy()
    significant["Winner"] = (
        significant["AUC_Diff"].lt(0).map({True: alternative, False: reference})
    )
    patterns = (
        significant.groupby(["TF", "Winner"])["Dataset"]
        .agg(lambda names: "; ".join(sorted(names)))
        .unstack("Winner", fill_value="")
        .reindex(columns=[alternative, reference], fill_value="")
        .rename(
            columns={
                alternative: f"{column_prefix}_Improved_Prediction_Datasets",
                reference: f"{column_prefix}_Worsened_Prediction_Datasets",
            }
        )
        .rename_axis(columns=None)
        .reset_index()
    )

    wins = significant["Winner"].value_counts()
    summary = (
        f"{alternative} won {wins.get(alternative, 0)}, "
        f"{reference} won {wins.get(reference, 0)} "
        f"({len(significant)} significant of {len(results)} tested)."
    )
    return patterns, summary


def create_pairwise_tables(spec: PairwiseTables) -> dict[str, pd.DataFrame]:
    source = PAIRWISE_DIRS[spec.analysis] / "pairwise_delong.tsv"
    pairs = pd.read_csv(
        source, sep="\t", dtype={"DeLong_Significant_FDR_BH": "boolean"}
    )
    if pairs[["TF", "Dataset", "Reference", spec.column]].isna().any().any():
        raise ValueError(f"Missing TF, dataset, or option in {source}")

    tables, summaries = {}, []
    for index, (alternative, (prefix, slug)) in enumerate(
        spec.alternatives.items(), start=1
    ):
        number = f"{spec.number}.{index}"
        table, summary = pairwise_patterns(
            pairs, spec.column, alternative, prefix, source
        )
        name = (
            f"Table-S{number}_{spec.analysis}_consistent_winners_"
            f"{spec.reference}_vs_{slug}.tsv"
        )
        tables[name] = table
        summaries.append(f"Table S{number}. {summary}")

    noun = spec.column.lower()
    first, last = f"{spec.number}.1", f"{spec.number}.{len(spec.alternatives)}"
    report = "\n".join(
        [
            f"Pairwise {noun} win totals (Tables S{first}–S{last})",
            "",
            "Each BH-significant DeLong result (FDR 0.10) counts as one win",
            f"for the {noun} with the higher paired AUROC for that TF–dataset pair.",
            "",
            *summaries,
            "",
        ]
    )
    path = SUPPLEMENTARY_DIR / f"Table-S{spec.number}_pairwise_{noun}_win_totals.txt"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(report, encoding="utf-8")
    print(report, end="")
    return tables


def create_tables() -> dict[str, pd.DataFrame]:
    tables = {
        "Table-S1_methods_comparison.tsv": build_comparison_table(
            "methods", "Method", METHOD_NAMES
        ),
        "Table-S2_weights_comparison.tsv": build_comparison_table(
            "weights", "Weight", WEIGHT_NAMES
        ),
        "Table-S3_priors_comparison_available_tfs.tsv": build_priors_table(
            "available_tfs"
        ),
        "Table-S4_priors_comparison_common_tfs.tsv": build_priors_table("common_tfs"),
    }
    for filename, table in tables.items():
        tables[filename] = table.sort_values(
            ["TF", "Dataset"], kind="stable"
        ).reset_index(drop=True)
        save_tsv(tables[filename], SUPPLEMENTARY_DIR / filename)

    patterns = {
        "Table-S5_weights_consistent_winners_all_weights.tsv": winning_patterns(
            RESULTS_DIR / "weights_comparison/statistics/delong_comparisons.tsv",
            "Top_Weight",
            "Consistent winning weight",
        ),
        "Table-S6_priors_consistent_winners_all_priors.tsv": winning_patterns(
            RESULTS_DIR
            / "priors_comparison/statistics"
            / "delong_comparisons_with_ensemble_common_tfs.tsv",
            "Top_Prior",
            "Consistent winning prior",
        ),
    }
    for spec in PAIRWISE_TABLES:
        patterns.update(create_pairwise_tables(spec))

    for filename, table in patterns.items():
        save_tsv(table, SUPPLEMENTARY_DIR / filename)
    tables.update(patterns)
    return tables
