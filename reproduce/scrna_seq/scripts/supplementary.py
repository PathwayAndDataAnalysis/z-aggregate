from typing import NamedTuple

import pandas as pd
from common import (
    METHOD_STYLES,
    METHODS,
    PAIRWISE_DIRS,
    PRIOR_LABELS,
    RESULTS_DIR,
    WEIGHT_LABELS,
    method_label,
    save_tsv,
)
from scenic import METHOD_LABELS as SCENIC_LABELS
from scenic import SCENIC_LABEL
from scenic import result_directory as scenic_directory

SUPPLEMENTARY_DIR = RESULTS_DIR / "supplementary"
TABLE_KEYS = ["Dataset", "TF"]
MWU_METRICS = {
    "P_Value": "MWU p-value",
    "Adjusted_P_Value": "MWU adjusted p-value",
    "ROC_AUC": "ROC AUC",
}
METHOD_NAMES = {method_label(name): METHOD_STYLES[name]["label"] for name in METHODS}
WEIGHT_NAMES = {weight: WEIGHT_LABELS[weight] for weight in sorted(WEIGHT_LABELS)}


class PairwiseTables(NamedTuple):
    """Tables S<number>.1, S<number>.2, ... of one analysis."""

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
        {method_label(m): (METHOD_STYLES[m]["label"], m.lower()) for m in METHODS[1:]},
    ),
    PairwiseTables(
        "2",
        "weights",
        "Weight",
        "uniform",
        {
            "CORRELATION": ("correlation", "correlation"),
            "SPECIFICITY": ("specificity", "specificity"),
            "DENSITY": ("density", "density"),
        },
    ),
]


# Methods compared with default SCENIC, in the column order of Table S5.
SCENIC_COMPARISONS = [
    "z-aggregate_ensemble_CORRELATION",
    "z-aggregate_ensemble_UNIFORM",
    "SCENIC_modif-1",
    "SCENIC_modif-2",
]
# Pairwise comparisons with default SCENIC, in the order of Tables S5.1, S5.2, ...
SCENIC_PAIRWISE = {
    "z-aggregate_ensemble_CORRELATION": "z_aggregate_correlation",
    "SCENIC_modif-1": "modif_1",
    "SCENIC_modif-2": "modif_2",
}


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
    return widen_mwu_metrics(
        pd.read_csv(mwu_path, sep="\t"), variant_column, variant_names, str(mwu_path)
    )


def widen_mwu_metrics(mwu_tests, variant_column, variant_names, source):
    mwu_metrics = mwu_tests.reindex(columns=[*TABLE_KEYS, variant_column, *MWU_METRICS])
    require_unique(mwu_metrics, [*TABLE_KEYS, variant_column], source)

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
        f"{variant_names[variant]} {MWU_METRICS[metric]}"
        for metric, variant in values.columns
    ]
    return values


def build_delong_summary(delong_path, variant_column, variant_names, block_name=None):
    prefix = f"{block_name} " if block_name is not None else ""
    winner_column = f"{block_name or 'Best'} (Winner)"
    top_column = f"Top_{variant_column}"
    second_column = f"Second_{variant_column}"
    pair_column = f"{prefix}Top, Runner-up"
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
            "DeLong_P_Value": f"{prefix}DeLong p-value",
            "DeLong_P_Value_FDR_BH": f"{prefix}DeLong adjusted p-value",
        }
    )[
        [
            *TABLE_KEYS,
            pair_column,
            f"{prefix}DeLong p-value",
            f"{prefix}DeLong adjusted p-value",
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


def build_pairwise_table(pairs, column, alternative, name, source):
    """One row per tested TF-dataset pair; differences are reference - alternative."""
    results = pairs.loc[pairs[column].eq(alternative)]
    if results.empty:
        raise ValueError(f"No {alternative} rows in {source}")
    require_unique(results, ["TF", "Dataset"], f"{source} ({alternative})")
    reference = results["Reference"].iloc[0]
    reference_name = WEIGHT_NAMES.get(reference, reference)

    difference = results["ROC_AUC_Reference"] - results["ROC_AUC_Compared"]
    significant = results["DeLong_Significant_FDR_BH"].eq(True)
    better = pd.Series("", index=results.index)
    better[significant & difference.gt(0)] = reference_name
    better[significant & difference.lt(0)] = name

    table = (
        pd.DataFrame(
            {
                "TF": results["TF"],
                "Dataset": results["Dataset"],
                f"{reference_name} ROC AUC": results["ROC_AUC_Reference"],
                f"{name} ROC AUC": results["ROC_AUC_Compared"],
                f"AUC difference ({reference_name} - {name})": difference,
                "DeLong p-value": results["DeLong_P_Value"],
                "DeLong adjusted p-value": results["DeLong_P_Value_FDR_BH"],
                f"Better {column.lower()}": better,
            }
        )
        .sort_values(["TF", "Dataset"])
        .reset_index(drop=True)
    )
    summary = (
        f"{name} won {better.eq(name).sum()}, "
        f"{reference_name} won {better.eq(reference_name).sum()} "
        f"({significant.sum()} significant of {len(results)} tested)."
    )
    return table, summary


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
        table, summary = build_pairwise_table(
            pairs, spec.column, alternative, prefix, source
        )
        name = (
            f"Table-S{number}_{spec.analysis}_pairwise_{spec.reference}_vs_{slug}.tsv"
        )
        tables[name] = table
        summaries.append(f"Table S{number}. {summary}")

    print_win_totals(spec.number, spec.column.lower(), summaries)
    return tables


def print_win_totals(number, noun, summaries) -> None:
    report = "\n".join(
        [
            f"Pairwise {noun} win totals (Tables S{number}.1–S{number}.{len(summaries)})",
            "",
            "Each BH-significant DeLong result (FDR 0.10) counts as one win",
            f"for the {noun} with the higher paired AUROC for that TF–dataset pair.",
            "",
            *summaries,
            "",
        ]
    )
    print(report, end="")


def build_scenic_table() -> pd.DataFrame:
    """MWU results of default SCENIC and every method compared with it.

    Default SCENIC is tested again in each comparison, on the TFs that both methods
    score. Its results come from the comparison that covers the most TFs.
    """
    defaults, alternatives = [], []
    for comparison in SCENIC_COMPARISONS:
        path = scenic_directory(comparison, "statistics") / "mwu_tests.tsv"
        tests = pd.read_csv(path, sep="\t")
        is_default = tests["Method"].eq(SCENIC_LABEL)
        defaults.append(tests.loc[is_default])
        alternatives.append(tests.loc[~is_default])

    default = max(defaults, key=len)
    values = default.set_index(TABLE_KEYS)[["P_Value", "ROC_AUC"]]
    for other in defaults:
        other_values = other.set_index(TABLE_KEYS)[["P_Value", "ROC_AUC"]]
        if not other_values.equals(values.reindex(other_values.index)):
            raise ValueError("Default SCENIC results differ between comparisons")

    labels = [SCENIC_LABEL, *(SCENIC_LABELS[name] for name in SCENIC_COMPARISONS)]
    return widen_mwu_metrics(
        pd.concat([default, *alternatives], ignore_index=True),
        "Method",
        {label: label for label in labels},
        "SCENIC MWU tests",
    ).reset_index()


def scenic_pairs(path, reference, alternative) -> pd.DataFrame:
    """Reorder top/second DeLong results as reference vs alternative."""
    results = pd.read_csv(path, sep="\t")
    methods = results[["Top_Method", "Second_Method"]]
    if not methods.apply(set, axis=1).eq({reference, alternative}).all():
        raise ValueError(f"Unexpected methods in {path}")
    reference_top = results["Top_Method"].eq(reference)
    top, second = results["Top_ROC_AUC"], results["Second_ROC_AUC"]
    return results.assign(
        Reference=reference,
        Method=alternative,
        ROC_AUC_Reference=top.where(reference_top, second),
        ROC_AUC_Compared=second.where(reference_top, top),
    )


def create_scenic_pairwise_tables() -> dict[str, pd.DataFrame]:
    tables, summaries = {}, []
    for index, (comparison, slug) in enumerate(SCENIC_PAIRWISE.items(), start=1):
        source = scenic_directory(comparison, "statistics") / "delong_comparisons.tsv"
        # Default SCENIC is the alternative, so AUC differences are method - default.
        pairs = scenic_pairs(source, SCENIC_LABELS[comparison], SCENIC_LABEL)
        table, summary = build_pairwise_table(
            pairs, "Method", SCENIC_LABEL, SCENIC_LABEL, source
        )
        tables[f"Table-S5.{index}_scenic_pairwise_default_vs_{slug}.tsv"] = table
        summaries.append(f"Table S5.{index}. {summary}")
    print_win_totals("5", "method", summaries)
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
        "Table-S5_scenic_comparison.tsv": build_scenic_table(),
    }
    for filename, table in tables.items():
        tables[filename] = table.sort_values(
            ["TF", "Dataset"], kind="stable"
        ).reset_index(drop=True)
        save_tsv(tables[filename], SUPPLEMENTARY_DIR / filename)

    pairwise = {}
    for spec in PAIRWISE_TABLES:
        pairwise.update(create_pairwise_tables(spec))
    pairwise.update(create_scenic_pairwise_tables())

    for filename, table in pairwise.items():
        save_tsv(table, SUPPLEMENTARY_DIR / filename)
    tables.update(pairwise)
    return tables
