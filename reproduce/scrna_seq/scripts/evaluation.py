import gc
from pathlib import Path

import numpy as np
import pandas as pd
from common import (
    AUCELL_METHODS,
    DATASETS_DIR,
    METHODS,
    PAIRWISE_DIRS,
    PRIOR_TYPE,
    PRIORS,
    RESULTS_DIR,
    SCORES_DIR,
    WEIGHT_TYPE,
    WEIGHTS,
    load_conditions,
    load_dataset_params,
    method_label,
    read_score_table,
    save_tsv,
    score_path,
    select_datasets,
    write_table,
)
from sklearn.metrics import roc_auc_score
from stat_tests import (
    apply_fdr_bh,
    bh_correct_by_method,
    delong_roc_test,
    mann_whitney_values,
)
from tqdm.auto import tqdm

MWU_ALPHA = 0.1
DELONG_ALPHA = 0.1
MIN_PVALUE = 1e-300


def mwu_columns(group_col: str) -> list[str]:
    return [
        "Dataset",
        "TF",
        group_col,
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


def delong_columns(group_col: str, *, runner_up_details: bool = False) -> list[str]:
    details = runner_up_details
    return [
        "Dataset",
        "TF",
        *(["DeLong_Unavailable_Methods"] if details else []),
        f"Top_{group_col}",
        "Top_ROC_AUC",
        "Top_MWU_Adjusted_P_Value",
        "Top_MWU_Significant_FDR_BH",
        "Top_N_Cells",
        "Top_N_Pos",
        "Top_N_Control",
        f"Second_{group_col}",
        "Second_ROC_AUC",
        *(
            [
                "Second_Method_Rank",
                "AUCell_RunnerUp_Skipped",
                "Skipped_Method",
                "Skipped_ROC_AUC",
            ]
            if details
            else []
        ),
        "Second_MWU_Adjusted_P_Value",
        "Second_MWU_Significant_FDR_BH",
        "AUC_Diff",
        "DeLong_Z",
        "DeLong_P_Value",
        "DeLong_P_Value_FDR_BH",
        "DeLong_Significant_FDR_BH",
    ]


def build_score_matrix(
    tf: str,
    eval_cells: pd.Index,
    scores: dict[str, pd.DataFrame],
    y_true: pd.Series | None = None,
) -> pd.DataFrame:
    if y_true is None:
        score_mat = pd.DataFrame(index=eval_cells)
        for name, df_scores in scores.items():
            if tf not in df_scores.columns:
                continue
            score_mat[name] = pd.to_numeric(
                df_scores.loc[eval_cells, tf],
                errors="coerce",
            )
        return score_mat.dropna(axis=1, how="all").dropna(axis=0, how="any")

    score_mat = pd.DataFrame(index=eval_cells)
    for name, df_scores in scores.items():
        if tf not in df_scores.columns:
            continue

        column = pd.to_numeric(
            df_scores[tf].reindex(eval_cells),
            errors="coerce",
        ).replace([np.inf, -np.inf], np.nan)
        valid = column.notna()
        if (valid & y_true.eq(1)).sum() < 2 or (valid & y_true.eq(0)).sum() < 2:
            continue

        score_mat[name] = column
    return score_mat.dropna(axis=0, how="any")


def rank_auc_scores(y: np.ndarray, score_mat: pd.DataFrame) -> list[dict]:
    results = []
    for name in score_mat.columns:
        pred = score_mat[name].to_numpy(dtype=float)
        if not np.isfinite(pred).all():
            continue
        try:
            auc = roc_auc_score(y, pred)
        except Exception:
            continue
        results.append({"name": name, "auc": float(auc), "pred": pred})
    return sorted(results, key=lambda item: item["auc"], reverse=True)


def correct_mwu(
    rows: list[dict],
    *,
    groups: list[str],
    group_col: str,
    columns: list[str],
) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame(columns=columns)

    df = bh_correct_by_method(
        pd.DataFrame(rows),
        methods=groups,
        method_col=group_col,
        alpha=MWU_ALPHA,
        min_pvalue=MIN_PVALUE,
    )
    missing = [col for col in columns if col not in df.columns]
    if missing:
        raise ValueError(f"MWU output is missing columns: {missing}")
    return df[columns].sort_values(
        ["Dataset", group_col, "Adjusted_P_Value", "P_Value"],
    )


def finite_scores(column: np.ndarray, positions: np.ndarray) -> np.ndarray:
    values = column[positions[positions >= 0]]
    return values[np.isfinite(values)]


def score_column(table: pd.DataFrame, tf: str) -> np.ndarray:
    return pd.to_numeric(table[tf], errors="coerce").to_numpy(dtype=float)


def compute_mwu_for_dataset(
    dataset_name: str,
    params: dict,
    condition_clean: pd.Series,
    scores: dict[str, pd.DataFrame],
    *,
    groups: list[str],
    group_col: str,
) -> pd.DataFrame:
    columns = mwu_columns(group_col)
    labels = condition_clean.to_numpy()
    control = labels == "control"
    if control.sum() < 2:
        return pd.DataFrame(columns=columns)

    positions = {
        name: table.index.get_indexer(condition_clean.index)
        for name, table in scores.items()
    }
    rows: list[dict] = []
    for tf in tqdm(list(params["common_perturbed_tfs"]), desc=f"MWU {dataset_name}"):
        perturbed = labels == tf
        if perturbed.sum() < 2:
            continue

        for name in groups:
            table = scores.get(name)
            if table is None or tf not in table.columns:
                continue
            column = score_column(table, tf)
            result = mann_whitney_values(
                finite_scores(column, positions[name][perturbed]),
                finite_scores(column, positions[name][control]),
                params["is_activation"],
                MIN_PVALUE,
            )
            if result is not None:
                rows.append(
                    {"Dataset": dataset_name, "TF": tf, group_col: name, **result}
                )

    return correct_mwu(rows, groups=groups, group_col=group_col, columns=columns)


def compute_delong_top2_for_dataset(
    dataset_name: str,
    params: dict,
    condition_clean: pd.Series,
    scores: dict[str, pd.DataFrame],
    mwu_df: pd.DataFrame,
    *,
    group_col: str,
    empty_columns: list[str] | None = None,
    available_methods: bool = False,
) -> pd.DataFrame:
    if mwu_df.empty:
        return pd.DataFrame(columns=empty_columns)

    mwu_lookup = mwu_df.set_index(["Dataset", "TF", group_col])
    rows: list[dict] = []

    for tf in tqdm(list(params["common_perturbed_tfs"]), desc=f"DeLong {dataset_name}"):
        eval_cells = pd.Index(
            condition_clean.index[
                (condition_clean == tf) | (condition_clean == "control")
            ]
        )
        if len(eval_cells) == 0:
            continue

        y_true = (condition_clean.loc[eval_cells] == tf).astype(int)
        if y_true.nunique() < 2:
            continue

        score_mat = build_score_matrix(
            tf, eval_cells, scores, y_true if available_methods else None
        )
        if score_mat.shape[1] < 2 or score_mat.empty:
            continue

        y = y_true.loc[score_mat.index].to_numpy(dtype=int)
        if available_methods:
            if (y == 1).sum() < 2 or (y == 0).sum() < 2:
                continue
        elif np.unique(y).size < 2:
            continue

        if not params["is_activation"]:
            score_mat = -score_mat

        results = rank_auc_scores(y, score_mat)
        if len(results) < 2:
            continue

        top1, top2 = results[0], results[1]
        second_rank, skipped = 2, None
        if top1["name"] in AUCELL_METHODS and top2["name"] in AUCELL_METHODS:
            skipped = top2
            comparator = next(
                (
                    (rank, item)
                    for rank, item in enumerate(results[2:], start=3)
                    if item["name"] not in AUCELL_METHODS
                ),
                None,
            )
            if comparator is None:
                continue
            second_rank, top2 = comparator

        top_key = (dataset_name, tf, top1["name"])
        second_key = (dataset_name, tf, top2["name"])
        if top_key not in mwu_lookup.index:
            continue

        top_mwu_adj = float(mwu_lookup.loc[top_key, "Adjusted_P_Value"])
        top_mwu_sig = bool(mwu_lookup.loc[top_key, "Significant_FDR_BH"])
        if not top_mwu_sig:
            continue
        if second_key in mwu_lookup.index:
            second_mwu_adj = float(mwu_lookup.loc[second_key, "Adjusted_P_Value"])
            second_mwu_sig = bool(mwu_lookup.loc[second_key, "Significant_FDR_BH"])
        else:
            second_mwu_adj, second_mwu_sig = np.nan, False

        _, _, z, p = delong_roc_test(y, top1["pred"], top2["pred"])
        rows.append(
            {
                "Dataset": dataset_name,
                "TF": tf,
                "DeLong_Unavailable_Methods": ";".join(
                    name for name in scores if name not in score_mat.columns
                ),
                f"Top_{group_col}": top1["name"],
                "Top_ROC_AUC": top1["auc"],
                "Top_MWU_Adjusted_P_Value": top_mwu_adj,
                "Top_MWU_Significant_FDR_BH": top_mwu_sig,
                "Top_N_Cells": int(len(y)),
                "Top_N_Pos": int(np.sum(y)),
                "Top_N_Control": int(len(y) - np.sum(y)),
                f"Second_{group_col}": top2["name"],
                "Second_ROC_AUC": top2["auc"],
                "Second_Method_Rank": second_rank,
                "AUCell_RunnerUp_Skipped": skipped is not None,
                "Skipped_Method": skipped["name"] if skipped is not None else "",
                "Skipped_ROC_AUC": skipped["auc"] if skipped is not None else np.nan,
                "Second_MWU_Adjusted_P_Value": second_mwu_adj,
                "Second_MWU_Significant_FDR_BH": second_mwu_sig,
                "AUC_Diff": float(top1["auc"] - top2["auc"]),
                "DeLong_Z": z,
                "DeLong_P_Value": p,
            }
        )

    return pd.DataFrame(rows)


def correct_delong_by_dataset(
    delong_raw: pd.DataFrame, *, columns: list[str]
) -> pd.DataFrame:
    if delong_raw.empty:
        return pd.DataFrame(columns=columns)

    corrected_frames = []
    for _, dataset_df in delong_raw.groupby("Dataset", sort=True):
        dataset_df = apply_fdr_bh(
            dataset_df,
            p_col="DeLong_P_Value",
            adjusted_col="DeLong_P_Value_FDR_BH",
            significant_col="DeLong_Significant_FDR_BH",
            alpha=DELONG_ALPHA,
        )
        dataset_df["DeLong_Significant_FDR_BH"] = (
            dataset_df["DeLong_Significant_FDR_BH"].fillna(False).astype(bool)
        )
        corrected_frames.append(dataset_df)

    corrected = pd.concat(corrected_frames, ignore_index=True)
    for col in columns:
        if col not in corrected.columns:
            corrected[col] = np.nan

    return corrected[columns].sort_values(
        ["Dataset", "Top_ROC_AUC", "AUC_Diff"],
        ascending=[True, False, False],
    )


def make_performance_summary(
    merged_mwu: pd.DataFrame,
    merged_delong: pd.DataFrame,
    *,
    groups: list[str],
    group_col: str,
) -> pd.DataFrame:
    summary = pd.DataFrame({group_col: groups})
    if not merged_mwu.empty:
        mwu_summary = merged_mwu.groupby(group_col, as_index=False).agg(
            MWU_Tests=("TF", "size"),
            MWU_Significant=("Significant_FDR_BH", "sum"),
            MWU_Mean_ROC_AUC=("ROC_AUC", "mean"),
            MWU_Median_ROC_AUC=("ROC_AUC", "median"),
        )
        summary = summary.merge(mwu_summary, on=group_col, how="left")

    if not merged_delong.empty:
        top_summary = (
            merged_delong.groupby(f"Top_{group_col}", as_index=False)
            .agg(
                DeLong_Top2_Tests=("TF", "size"),
                Best_Count_DeLong_Significant=("DeLong_Significant_FDR_BH", "sum"),
                Top_Mean_ROC_AUC=("Top_ROC_AUC", "mean"),
                Top_Median_ROC_AUC=("Top_ROC_AUC", "median"),
                Mean_AUC_Diff=("AUC_Diff", "mean"),
                Median_AUC_Diff=("AUC_Diff", "median"),
            )
            .rename(columns={f"Top_{group_col}": group_col})
        )
        second_summary = (
            merged_delong.groupby(f"Second_{group_col}", as_index=False)
            .agg(**{f"Second_{group_col}_Count": ("TF", "size")})
            .rename(columns={f"Second_{group_col}": group_col})
        )
        summary = summary.merge(top_summary, on=group_col, how="left")
        summary = summary.merge(second_summary, on=group_col, how="left")

    count_cols = [
        "MWU_Tests",
        "MWU_Significant",
        "DeLong_Top2_Tests",
        "Best_Count_DeLong_Significant",
        f"Second_{group_col}_Count",
    ]
    for col in count_cols:
        if col not in summary.columns:
            summary[col] = 0
        summary[col] = summary[col].fillna(0).astype(int)

    for col in summary.columns.difference([group_col, *count_cols], sort=False):
        summary[col] = pd.to_numeric(summary[col], errors="coerce")

    return summary.sort_values(
        ["Best_Count_DeLong_Significant", "DeLong_Top2_Tests", "MWU_Significant"],
        ascending=[False, False, False],
    )


def finish_comparison(
    all_mwu: list[pd.DataFrame],
    all_delong_raw: list[pd.DataFrame],
    *,
    groups: list[str],
    group_col: str,
    delong_cols: list[str],
    out_dir: Path,
    write=save_tsv,
) -> None:
    if all_mwu:
        merged_mwu = pd.concat(all_mwu, ignore_index=True).sort_values(
            ["Dataset", group_col, "Adjusted_P_Value", "P_Value"],
        )
    else:
        merged_mwu = pd.DataFrame(columns=mwu_columns(group_col))
    write(merged_mwu, out_dir / "mwu_tests.tsv")

    if all_delong_raw:
        merged_delong = correct_delong_by_dataset(
            pd.concat(all_delong_raw, ignore_index=True), columns=delong_cols
        )
    else:
        merged_delong = pd.DataFrame(columns=delong_cols)
    write(merged_delong, out_dir / "delong_comparisons.tsv")

    summary = make_performance_summary(
        merged_mwu, merged_delong, groups=groups, group_col=group_col
    )
    write(summary, out_dir / "performance_summary.tsv")


def dataset_header(dataset: str) -> None:
    print(f"\n{'=' * 80}\n{dataset}\n{'=' * 80}")


REFERENCE_BETTER = "reference better"
COMPARED_BETTER = "compared better"
NO_DIFFERENCE = "no significant difference"


def pairwise_columns(group_col: str) -> list[str]:
    return [
        "Dataset",
        "TF",
        "Reference",
        group_col,
        "N_Pos",
        "N_Control",
        "MWU_Significant_Reference",
        "MWU_Significant_Compared",
        "ROC_AUC_Reference",
        "ROC_AUC_Compared",
        "AUC_Diff",
        "DeLong_Z",
        "DeLong_P_Value",
        "DeLong_P_Value_FDR_BH",
        "DeLong_Significant_FDR_BH",
        "Outcome",
    ]


def oriented_scores(table, tf, rows, sign) -> np.ndarray:
    values = np.full(len(rows), np.nan)
    if tf in table.columns:
        values[rows >= 0] = score_column(table, tf)[rows[rows >= 0]]
    return sign * values


def compute_pairwise_for_dataset(
    dataset_name: str,
    params: dict,
    condition_clean: pd.Series,
    scores: dict[str, pd.DataFrame],
    mwu_df: pd.DataFrame,
    *,
    options: list[str],
    group_col: str,
) -> pd.DataFrame:
    reference = options[0]
    if reference not in scores or mwu_df.empty:
        return pd.DataFrame()
    labels = condition_clean.to_numpy()
    control = labels == "control"
    sign = 1.0 if params["is_activation"] else -1.0
    significant = set(
        mwu_df.loc[
            mwu_df["Significant_FDR_BH"].astype(bool), ["TF", group_col]
        ].itertuples(index=False, name=None)
    )
    positions = {
        name: table.index.get_indexer(condition_clean.index)
        for name, table in scores.items()
    }
    rows = []
    for tf in params["common_perturbed_tfs"]:
        compared = [
            option
            for option in options[1:]
            if option in scores
            and ((tf, reference) in significant or (tf, option) in significant)
        ]
        if not compared:
            continue
        perturbed = labels == tf
        cells = np.flatnonzero(perturbed | control)
        y_all = perturbed[cells].astype(int)
        ref = oriented_scores(scores[reference], tf, positions[reference][cells], sign)
        for option in compared:
            other = oriented_scores(scores[option], tf, positions[option][cells], sign)
            shared = np.isfinite(ref) & np.isfinite(other)
            y = y_all[shared]
            if y.sum() < 2 or (1 - y).sum() < 2:
                continue
            _, _, z, p = delong_roc_test(y, ref[shared], other[shared])
            auc_reference = roc_auc_score(y, ref[shared])
            auc_compared = roc_auc_score(y, other[shared])
            rows.append(
                {
                    "Dataset": dataset_name,
                    "TF": tf,
                    "Reference": reference,
                    group_col: option,
                    "N_Pos": int(y.sum()),
                    "N_Control": int((1 - y).sum()),
                    "MWU_Significant_Reference": (tf, reference) in significant,
                    "MWU_Significant_Compared": (tf, option) in significant,
                    "ROC_AUC_Reference": auc_reference,
                    "ROC_AUC_Compared": auc_compared,
                    "AUC_Diff": auc_reference - auc_compared,
                    "DeLong_Z": z,
                    "DeLong_P_Value": p,
                }
            )
    return pd.DataFrame(rows)


def correct_pairwise(raw: pd.DataFrame, *, options: list[str], group_col: str):
    columns = pairwise_columns(group_col)
    if raw.empty:
        return pd.DataFrame(columns=columns)
    pairs = pd.concat(
        [
            apply_fdr_bh(
                frame,
                p_col="DeLong_P_Value",
                adjusted_col="DeLong_P_Value_FDR_BH",
                significant_col="DeLong_Significant_FDR_BH",
                alpha=DELONG_ALPHA,
            )
            for _, frame in raw.groupby(["Dataset", group_col])
        ],
        ignore_index=True,
    )
    significant = pairs["DeLong_Significant_FDR_BH"].fillna(False).astype(bool)
    pairs["DeLong_Significant_FDR_BH"] = significant
    pairs["Outcome"] = np.select(
        [significant & (pairs["AUC_Diff"] > 0), significant & (pairs["AUC_Diff"] < 0)],
        [REFERENCE_BETTER, COMPARED_BETTER],
        default=NO_DIFFERENCE,
    )
    order = {option: rank for rank, option in enumerate(options)}
    pairs["_order"] = pairs[group_col].map(order)
    return pairs.sort_values(["_order", "Dataset", "DeLong_P_Value"])[columns]


def wilcoxon_p(differences: pd.Series) -> float:
    from scipy.stats import wilcoxon

    nonzero = differences[differences != 0]
    return wilcoxon(nonzero).pvalue if len(nonzero) >= 5 else np.nan


def make_pairwise_summary(
    pairs: pd.DataFrame, *, options: list[str], group_col: str
) -> pd.DataFrame:
    rows = []
    for option in options[1:]:
        frame = pairs.loc[pairs[group_col].eq(option)]
        if frame.empty:
            continue
        outcome = frame["Outcome"].value_counts()
        rows.append(
            {
                "Reference": options[0],
                group_col: option,
                "Pairs": len(frame),
                "TFs": frame["TF"].nunique(),
                "Reference_Better": outcome.get(REFERENCE_BETTER, 0),
                "No_Difference": outcome.get(NO_DIFFERENCE, 0),
                "Compared_Better": outcome.get(COMPARED_BETTER, 0),
                "Mean_AUC_Reference": frame["ROC_AUC_Reference"].mean(),
                "Mean_AUC_Compared": frame["ROC_AUC_Compared"].mean(),
                "Mean_AUC_Diff": frame["AUC_Diff"].mean(),
                "Wilcoxon_P_TFs": wilcoxon_p(frame.groupby("TF")["AUC_Diff"].mean()),
            }
        )
    return pd.DataFrame(
        rows,
        columns=[
            "Reference",
            group_col,
            "Pairs",
            "TFs",
            "Reference_Better",
            "No_Difference",
            "Compared_Better",
            "Mean_AUC_Reference",
            "Mean_AUC_Compared",
            "Mean_AUC_Diff",
            "Wilcoxon_P_TFs",
        ],
    )


def finish_pairwise(
    analysis: str,
    raw: list[pd.DataFrame],
    *,
    options: list[str],
    group_col: str,
    write=save_tsv,
) -> None:
    from plotting import plot_pairwise_wins

    out_dir = PAIRWISE_DIRS[analysis]
    pairs = correct_pairwise(
        pd.concat(raw, ignore_index=True) if raw else pd.DataFrame(),
        options=options,
        group_col=group_col,
    )
    write(pairs, out_dir / "pairwise_delong.tsv")
    summary = make_pairwise_summary(pairs, options=options, group_col=group_col)
    write(summary, out_dir / "pairwise_summary.tsv")
    if not summary.empty:
        plot_pairwise_wins(analysis)


def roc_selection(roc, datasets: list[str] | None) -> dict:
    from plotting import roc_datasets

    return roc_datasets(roc.analysis, datasets)


def compare_methods(datasets: list[str] | None, roc) -> None:
    out_dir = RESULTS_DIR / "methods_comparison" / "statistics"
    print(f"\nSix-method comparison: {', '.join(method_label(m) for m in METHODS)}")
    delong_cols = delong_columns("Method", runner_up_details=True)
    plotted = roc_selection(roc, datasets)
    all_mwu, all_delong_raw, pairwise_raw = [], [], []

    for dataset, params in select_datasets(
        load_dataset_params(PRIOR_TYPE), datasets
    ).items():
        dataset_header(dataset)
        if not (DATASETS_DIR / f"{dataset}.h5ad").exists():
            print(f"Skipping {dataset}: missing {DATASETS_DIR / f'{dataset}.h5ad'}")
            continue
        conditions, tables = None, {}
        if not (SCORES_DIR / dataset).exists():
            print(f"Skipping {dataset}: missing score directory {SCORES_DIR / dataset}")
        else:
            conditions = load_conditions(dataset)
            tf_list = list(params["common_perturbed_tfs"])
            for method in METHODS:
                path = score_path(dataset, method)
                if not path.exists():
                    print(f"Unavailable {dataset} | {method}: missing {path.name}")
                    continue
                tables[method] = read_score_table(path, tf_list)
                print(f"  loaded {method}: {path.name}")

            empty = pd.DataFrame(columns=tf_list, dtype=float)
            scores = {method: tables.get(method, empty) for method in METHODS}
            mwu = compute_mwu_for_dataset(
                dataset, params, conditions, scores, groups=METHODS, group_col="Method"
            )
            if not mwu.empty:
                all_mwu.append(mwu)
            delong = compute_delong_top2_for_dataset(
                dataset,
                params,
                conditions,
                scores,
                mwu,
                group_col="Method",
                available_methods=True,
            )
            if not delong.empty:
                all_delong_raw.append(delong)
            pairwise_raw.append(
                compute_pairwise_for_dataset(
                    dataset,
                    params,
                    conditions,
                    tables,
                    mwu,
                    options=METHODS,
                    group_col="Method",
                )
            )

        if dataset in plotted:
            roc.add_dataset(
                dataset,
                *plotted[dataset],
                load_conditions(dataset) if conditions is None else conditions,
                {f"{method}_{WEIGHT_TYPE}": t for method, t in tables.items()},
            )
        del conditions, tables
        gc.collect()

    finish_comparison(
        all_mwu,
        all_delong_raw,
        groups=METHODS,
        group_col="Method",
        delong_cols=delong_cols,
        out_dir=out_dir,
        write=write_table,
    )
    finish_pairwise(
        "methods", pairwise_raw, options=METHODS, group_col="Method", write=write_table
    )
    roc.finish()


def compare_weights(datasets: list[str] | None, roc) -> None:
    out_dir = RESULTS_DIR / "weights_comparison" / "statistics"
    delong_cols = delong_columns("Weight")
    plotted = roc_selection(roc, datasets)
    all_mwu, all_delong_raw, pairwise_raw = [], [], []

    for dataset, params in select_datasets(
        load_dataset_params(PRIOR_TYPE), datasets
    ).items():
        dataset_header(dataset)
        if not (DATASETS_DIR / f"{dataset}.h5ad").exists():
            print(f"Skipping {dataset}: missing {DATASETS_DIR / f'{dataset}.h5ad'}")
            continue
        conditions, tables = None, {}
        if not (SCORES_DIR / dataset).exists():
            print(f"Skipping {dataset}: missing score directory {SCORES_DIR / dataset}")
        else:
            conditions = load_conditions(dataset)
            tf_list = list(params["common_perturbed_tfs"])
            paths = {w: score_path(dataset, "z-aggregate", weight=w) for w in WEIGHTS}
            tables = {
                weight: read_score_table(path, tf_list)
                for weight, path in paths.items()
                if path.exists()
            }
            shared_cells = conditions.index
            for table in tables.values():
                shared_cells = shared_cells.intersection(table.index)
            missing = [w for w in WEIGHTS if w not in tables]
            if missing:
                print(f"Skipping {dataset}: missing {paths[missing[0]].name}")
            elif len(shared_cells) == 0:
                print(f"Skipping {dataset}: no shared cells")
            else:
                condition = conditions.loc[shared_cells]
                scores = {w: tables[w].loc[shared_cells, tf_list] for w in WEIGHTS}
                mwu = compute_mwu_for_dataset(
                    dataset,
                    params,
                    condition,
                    scores,
                    groups=WEIGHTS,
                    group_col="Weight",
                )
                delong = compute_delong_top2_for_dataset(
                    dataset, params, condition, scores, mwu, group_col="Weight"
                )
                if not mwu.empty:
                    all_mwu.append(mwu)
                if not delong.empty:
                    all_delong_raw.append(delong)
                pairwise_raw.append(
                    compute_pairwise_for_dataset(
                        dataset,
                        params,
                        condition,
                        scores,
                        mwu,
                        options=WEIGHTS,
                        group_col="Weight",
                    )
                )
                del condition, scores

        if dataset in plotted:
            roc.add_dataset(
                dataset,
                *plotted[dataset],
                load_conditions(dataset) if conditions is None else conditions,
                {f"z-aggregate_{weight}": t for weight, t in tables.items()},
            )
        del conditions, tables
        gc.collect()

    finish_comparison(
        all_mwu,
        all_delong_raw,
        groups=WEIGHTS,
        group_col="Weight",
        delong_cols=delong_cols,
        out_dir=out_dir,
    )
    finish_pairwise("weights", pairwise_raw, options=WEIGHTS, group_col="Weight")
    roc.finish()


BASE_PRIORS = ["causalpath", "collectri", "dorothea"]
PRIOR_DELONG_RUNS = [(False, True), (False, False), (True, True), (True, False)]
PRIOR_MWU_COLS = mwu_columns("Prior")
PRIOR_DELONG_COLS = [
    "Dataset",
    "TF",
    "Comparison_Type",
    "N_Available_Priors",
    "N_MWU_Significant_Options",
    "Top_Prior",
    "Top_ROC_AUC",
    "Top_MWU_Adjusted_P_Value",
    "Top_MWU_Significant_FDR_BH",
    "Top_N_Cells",
    "Top_N_Pos",
    "Top_N_Control",
    "Second_Prior",
    "Second_ROC_AUC",
    "Second_MWU_Adjusted_P_Value",
    "Second_MWU_Significant_FDR_BH",
    "AUC_Diff",
    "DeLong_Z",
    "DeLong_P_Value",
    "DeLong_P_Value_FDR_BH",
    "DeLong_Significant_FDR_BH",
]


def delong_run_label(include_ensemble: bool, using_common_tfs_only: bool) -> str:
    ensemble_label = "with_ensemble" if include_ensemble else "without_ensemble"
    tf_label = "common_tfs" if using_common_tfs_only else "available_tfs"
    return f"{ensemble_label}_{tf_label}"


def dataset_names(
    params_by_prior: dict[str, dict], priors: list[str], *, common_only: bool = False
) -> list[str]:
    dataset_sets = [set(params_by_prior[prior]) for prior in priors]
    combine = set.intersection if common_only else set.union
    return sorted(combine(*dataset_sets))


def filter_mwu_to_common_tfs_only(
    merged_mwu: pd.DataFrame, params_by_prior: dict[str, dict]
) -> pd.DataFrame:
    if merged_mwu.empty:
        return pd.DataFrame(columns=PRIOR_MWU_COLS)
    common_pairs = []
    for dataset_name in dataset_names(params_by_prior, PRIORS, common_only=True):
        tf_sets = [
            set(params_by_prior[prior][dataset_name]["common_perturbed_tfs"])
            for prior in PRIORS
        ]
        common_pairs.extend((dataset_name, tf) for tf in set.intersection(*tf_sets))
    if not common_pairs:
        return pd.DataFrame(columns=PRIOR_MWU_COLS)

    common_pair_index = pd.MultiIndex.from_tuples(common_pairs, names=["Dataset", "TF"])
    row_pair_index = pd.MultiIndex.from_frame(merged_mwu[["Dataset", "TF"]])
    out = merged_mwu.loc[
        row_pair_index.isin(common_pair_index) & merged_mwu["Prior"].isin(PRIORS)
    ].copy()
    if out.empty:
        return pd.DataFrame(columns=PRIOR_MWU_COLS)

    prior_counts = (
        out.drop_duplicates(["Dataset", "TF", "Prior"])
        .groupby(["Dataset", "TF"])["Prior"]
        .nunique()
    )
    valid_pair_index = prior_counts[prior_counts.eq(len(PRIORS))].index
    row_pair_index = pd.MultiIndex.from_frame(out[["Dataset", "TF"]])
    out = out.loc[row_pair_index.isin(valid_pair_index)].copy()
    if out.empty:
        return pd.DataFrame(columns=PRIOR_MWU_COLS)

    return out[PRIOR_MWU_COLS].sort_values(
        ["Dataset", "Prior", "Adjusted_P_Value", "P_Value"],
    )


def load_prior_scores(
    dataset_name: str, tf_list: list[str], priors: list[str], require_all: bool
) -> dict[str, pd.DataFrame] | None:
    score_dir = SCORES_DIR / dataset_name
    if not score_dir.exists():
        print(f"Skipping {dataset_name}: missing score directory {score_dir}")
        return None

    scores: dict[str, pd.DataFrame] = {}
    for prior in priors:
        path = score_path(dataset_name, "z-aggregate", prior, WEIGHT_TYPE)
        if not path.exists():
            msg = f"missing score file for {prior}: {path.name}"
            if require_all:
                print(f"Skipping {dataset_name}: {msg}")
                return None
            print(f"  Skipping {dataset_name} [{prior}]: {msg}")
            continue

        scores[prior] = read_score_table(path, tf_list)
        print(f"  loaded {prior}: {path.name}")

    if not scores:
        print(f"Skipping {dataset_name}: no selected prior score files loaded")
        return None
    return scores


def priors_mwu_for_dataset(
    dataset_name: str,
    tf_by_prior: dict[str, list[str]],
    is_activation: bool,
    condition_clean: pd.Series,
    prior_scores: dict[str, pd.DataFrame],
) -> pd.DataFrame:
    labels = condition_clean.to_numpy()
    control = labels == "control"
    if control.sum() < 2:
        return pd.DataFrame(columns=PRIOR_MWU_COLS)

    rows: list[dict] = []
    for prior, df_scores in prior_scores.items():
        positions = df_scores.index.get_indexer(condition_clean.index)
        for tf in tqdm(tf_by_prior[prior], desc=f"MWU {dataset_name} [{prior}]"):
            perturbed = labels == tf
            if perturbed.sum() < 2 or tf not in df_scores.columns:
                continue

            column = score_column(df_scores, tf)
            result = mann_whitney_values(
                finite_scores(column, positions[perturbed]),
                finite_scores(column, positions[control]),
                is_activation,
                MIN_PVALUE,
            )
            if result is not None:
                rows.append(
                    {"Dataset": dataset_name, "TF": tf, "Prior": prior, **result}
                )

    return correct_mwu(
        rows, groups=list(prior_scores), group_col="Prior", columns=PRIOR_MWU_COLS
    )


def get_mwu_value(mwu_lookup, key, column, default=np.nan):
    if key not in mwu_lookup.index:
        return default
    row = mwu_lookup.loc[key]
    if isinstance(row, pd.DataFrame):
        row = row.iloc[0]
    return row.get(column, default)


def get_mwu_significant(mwu_lookup, key) -> bool:
    value = get_mwu_value(mwu_lookup, key, "Significant_FDR_BH", False)
    return False if pd.isna(value) else bool(value)


def priors_delong_for_dataset(
    dataset_name: str,
    tf_list: list[str],
    is_activation: bool,
    condition_clean: pd.Series,
    prior_scores: dict[str, pd.DataFrame],
    mwu_df: pd.DataFrame,
    delong_priors: list[str],
    run_label: str,
    using_common_tfs_only: bool,
) -> pd.DataFrame:
    if mwu_df.empty:
        return pd.DataFrame()

    loaded_delong_priors = [prior for prior in delong_priors if prior in prior_scores]
    if not loaded_delong_priors:
        return pd.DataFrame()

    mwu_df = mwu_df[mwu_df["Prior"].isin(loaded_delong_priors)].copy()
    if mwu_df.empty:
        return pd.DataFrame()

    mwu_lookup = mwu_df.drop_duplicates(["Dataset", "TF", "Prior"]).set_index(
        ["Dataset", "TF", "Prior"]
    )
    sig_count_by_tf = (
        mwu_df[mwu_df["Significant_FDR_BH"].fillna(False).astype(bool)]
        .groupby(["Dataset", "TF"])["Prior"]
        .nunique()
        .to_dict()
    )
    mwu_candidate_tfs = set(mwu_df["TF"].astype(str).str.strip())
    candidate_tfs = sorted(
        set(tf_list) & set(condition_clean.unique()) & mwu_candidate_tfs
    )
    rows: list[dict] = []

    for tf in tqdm(candidate_tfs, desc=f"DeLong {dataset_name} [{run_label}]"):
        eval_cells = pd.Index(
            condition_clean.index[
                (condition_clean == tf) | (condition_clean == "control")
            ]
        )
        if len(eval_cells) == 0:
            continue
        y_true = (condition_clean.loc[eval_cells] == tf).astype(int)
        if y_true.nunique() < 2:
            continue

        score_mat = build_score_matrix(tf, eval_cells, prior_scores)
        if score_mat.empty:
            continue
        usable_priors = [p for p in loaded_delong_priors if p in score_mat.columns]
        if not usable_priors:
            continue

        score_mat = score_mat[usable_priors]
        y = y_true.loc[score_mat.index].to_numpy(dtype=int)
        if np.unique(y).size < 2:
            continue
        if not is_activation:
            score_mat = -score_mat

        prior_results = rank_auc_scores(y, score_mat)
        if not prior_results:
            continue
        single_available = len(prior_results) == 1
        if single_available and using_common_tfs_only:
            continue

        top1 = prior_results[0]
        top_key = (dataset_name, tf, top1["name"])
        if not get_mwu_significant(mwu_lookup, top_key):
            continue
        row = {
            "Dataset": dataset_name,
            "TF": tf,
            "Comparison_Type": (
                "single_available_significant" if single_available else "top2_delong"
            ),
            "N_Available_Priors": int(len(prior_results)),
            "N_MWU_Significant_Options": int(
                sig_count_by_tf.get((dataset_name, tf), 0)
            ),
            "Top_Prior": top1["name"],
            "Top_ROC_AUC": top1["auc"],
            "Top_MWU_Adjusted_P_Value": get_mwu_value(
                mwu_lookup, top_key, "Adjusted_P_Value"
            ),
            "Top_MWU_Significant_FDR_BH": True,
            "Top_N_Cells": int(len(y)),
            "Top_N_Pos": int(np.sum(y)),
            "Top_N_Control": int(len(y) - np.sum(y)),
            "Second_Prior": np.nan,
            "Second_ROC_AUC": np.nan,
            "Second_MWU_Adjusted_P_Value": np.nan,
            "Second_MWU_Significant_FDR_BH": False,
            "AUC_Diff": np.nan,
            "DeLong_Z": np.nan,
            "DeLong_P_Value": np.nan,
        }

        if not single_available:
            top2 = prior_results[1]
            second_key = (dataset_name, tf, top2["name"])
            _, _, z, p = delong_roc_test(y, top1["pred"], top2["pred"])
            row.update(
                {
                    "Second_Prior": top2["name"],
                    "Second_ROC_AUC": top2["auc"],
                    "Second_MWU_Adjusted_P_Value": get_mwu_value(
                        mwu_lookup, second_key, "Adjusted_P_Value"
                    ),
                    "Second_MWU_Significant_FDR_BH": get_mwu_significant(
                        mwu_lookup, second_key
                    ),
                    "AUC_Diff": float(top1["auc"] - top2["auc"]),
                    "DeLong_Z": z,
                    "DeLong_P_Value": p,
                }
            )
        rows.append(row)

    return pd.DataFrame(rows)


def correct_prior_delong_fdr(dataset_df: pd.DataFrame) -> pd.DataFrame:
    dataset_df = dataset_df.copy()
    dataset_df["DeLong_P_Value_FDR_BH"] = np.nan
    dataset_df["DeLong_Significant_FDR_BH"] = False

    tested_mask = dataset_df["Comparison_Type"].eq("top2_delong")
    if tested_mask.any():
        corrected = apply_fdr_bh(
            dataset_df.loc[tested_mask].copy(),
            p_col="DeLong_P_Value",
            adjusted_col="DeLong_P_Value_FDR_BH",
            significant_col="DeLong_Significant_FDR_BH",
            alpha=DELONG_ALPHA,
        )
        dataset_df.loc[tested_mask, "DeLong_P_Value_FDR_BH"] = corrected[
            "DeLong_P_Value_FDR_BH"
        ].to_numpy()
        dataset_df.loc[tested_mask, "DeLong_Significant_FDR_BH"] = corrected[
            "DeLong_Significant_FDR_BH"
        ].to_numpy()

    single_mask = dataset_df["Comparison_Type"].eq("single_available_significant")
    dataset_df.loc[single_mask, "DeLong_Significant_FDR_BH"] = True
    dataset_df["DeLong_Significant_FDR_BH"] = (
        dataset_df["DeLong_Significant_FDR_BH"].fillna(False).astype(bool)
    )
    return dataset_df


def correct_prior_delong(delong_raw: pd.DataFrame) -> pd.DataFrame:
    if delong_raw.empty:
        return pd.DataFrame(columns=PRIOR_DELONG_COLS)
    corrected = pd.concat(
        [
            correct_prior_delong_fdr(dataset_df)
            for _, dataset_df in delong_raw.groupby("Dataset", sort=True)
        ],
        ignore_index=True,
    )
    for col in PRIOR_DELONG_COLS:
        if col not in corrected.columns:
            corrected[col] = np.nan

    return corrected[PRIOR_DELONG_COLS].sort_values(
        ["Dataset", "Top_ROC_AUC", "AUC_Diff"],
        ascending=[True, False, False],
    )


def make_prior_performance_summary(
    merged_delong: pd.DataFrame, priors: list[str]
) -> pd.DataFrame:
    summary = pd.DataFrame({"Prior": priors})
    if not merged_delong.empty:
        top_summary = (
            merged_delong.groupby("Top_Prior", as_index=False)
            .agg(
                Top_Count=("TF", "size"),
                Best_Count_DeLong_Significant=("DeLong_Significant_FDR_BH", "sum"),
                Top2_DeLong_Tests=(
                    "Comparison_Type",
                    lambda x: int((x == "top2_delong").sum()),
                ),
                Single_Available_Significant_Count=(
                    "Comparison_Type",
                    lambda x: int((x == "single_available_significant").sum()),
                ),
                Top_Mean_ROC_AUC=("Top_ROC_AUC", "mean"),
                Top_Median_ROC_AUC=("Top_ROC_AUC", "median"),
                Mean_AUC_Diff=("AUC_Diff", "mean"),
                Median_AUC_Diff=("AUC_Diff", "median"),
            )
            .rename(columns={"Top_Prior": "Prior"})
        )
        second_summary = (
            merged_delong.dropna(subset=["Second_Prior"])
            .groupby("Second_Prior", as_index=False)
            .agg(Second_Prior_Count=("TF", "size"))
            .rename(columns={"Second_Prior": "Prior"})
        )
        summary = summary.merge(top_summary, on="Prior", how="left")
        summary = summary.merge(second_summary, on="Prior", how="left")

    count_cols = [
        "Top_Count",
        "Best_Count_DeLong_Significant",
        "Top2_DeLong_Tests",
        "Single_Available_Significant_Count",
        "Second_Prior_Count",
    ]
    for col in count_cols:
        if col not in summary.columns:
            summary[col] = 0
        summary[col] = summary[col].fillna(0).astype(int)
    for col in summary.columns.difference(["Prior", *count_cols], sort=False):
        summary[col] = pd.to_numeric(summary[col], errors="coerce")

    return summary.sort_values(
        ["Best_Count_DeLong_Significant", "Top_Count", "Top2_DeLong_Tests"],
        ascending=[False, False, False],
    )


def compare_priors(datasets: list[str] | None, roc) -> None:
    out_dir = RESULTS_DIR / "priors_comparison" / "statistics"
    params_by_prior = {prior: load_dataset_params(prior) for prior in PRIORS}
    if datasets is not None:
        select_datasets(
            {name: None for params in params_by_prior.values() for name in params},
            datasets,
        )
        params_by_prior = {
            prior: {name: p for name, p in params.items() if name in datasets}
            for prior, params in params_by_prior.items()
        }
    plotted = roc_selection(roc, datasets)

    all_mwu: list[pd.DataFrame] = []
    delong_raw = {run: [] for run in PRIOR_DELONG_RUNS}
    for dataset_name in dataset_names(params_by_prior, PRIORS):
        print(f"\n{'=' * 80}\nMWU {dataset_name}\n{'=' * 80}")
        if not (DATASETS_DIR / f"{dataset_name}.h5ad").exists():
            print(f"Skipping {dataset_name}: missing {dataset_name}.h5ad")
            continue

        listed = [prior for prior in PRIORS if dataset_name in params_by_prior[prior]]
        tf_by_prior = {
            prior: list(params_by_prior[prior][dataset_name]["common_perturbed_tfs"])
            for prior in listed
        }
        all_tfs = sorted(set().union(*tf_by_prior.values()))
        tables = load_prior_scores(dataset_name, all_tfs, listed, False) or {}
        conditions = load_conditions(dataset_name) if tables else None

        if not tables:
            print(f"Skipping {dataset_name}: no prior score files loaded")
        else:
            is_activation = bool(
                params_by_prior[next(iter(tables))][dataset_name]["is_activation"]
            )
            mwu_df = priors_mwu_for_dataset(
                dataset_name,
                {prior: tf_by_prior[prior] for prior in tables},
                is_activation,
                conditions,
                tables,
            )
            if not mwu_df.empty:
                all_mwu.append(mwu_df)
                mwu_common = filter_mwu_to_common_tfs_only(mwu_df, params_by_prior)
                for run in PRIOR_DELONG_RUNS:
                    delong_df = priors_delong_run(
                        dataset_name,
                        run,
                        params_by_prior,
                        tables,
                        conditions,
                        mwu_common if run[1] else mwu_df,
                    )
                    if delong_df is not None and not delong_df.empty:
                        delong_raw[run].append(delong_df)

        if dataset_name in plotted:
            roc.add_dataset(
                dataset_name,
                *plotted[dataset_name],
                load_conditions(dataset_name) if conditions is None else conditions,
                {f"z-aggregate_{p}_{WEIGHT_TYPE}": t for p, t in tables.items()},
            )
        del tables, conditions
        gc.collect()

    if all_mwu:
        merged_mwu = pd.concat(all_mwu, ignore_index=True).sort_values(
            ["Dataset", "Prior", "Adjusted_P_Value", "P_Value"],
        )
    else:
        merged_mwu = pd.DataFrame(columns=PRIOR_MWU_COLS)
    save_tsv(merged_mwu, out_dir / "mwu_tests_available_tfs.tsv")
    save_tsv(
        filter_mwu_to_common_tfs_only(merged_mwu, params_by_prior),
        out_dir / "mwu_tests_common_tfs.tsv",
    )

    for run in PRIOR_DELONG_RUNS:
        include_ensemble, _ = run
        run_label = delong_run_label(*run)
        merged_delong = (
            correct_prior_delong(pd.concat(delong_raw[run], ignore_index=True))
            if delong_raw[run]
            else pd.DataFrame(columns=PRIOR_DELONG_COLS)
        )
        save_tsv(merged_delong, out_dir / f"delong_comparisons_{run_label}.tsv")
        save_tsv(
            make_prior_performance_summary(
                merged_delong, PRIORS if include_ensemble else BASE_PRIORS
            ),
            out_dir / f"delong_summary_{run_label}.tsv",
        )
    roc.finish()


def priors_delong_run(
    dataset_name: str,
    run: tuple[bool, bool],
    params_by_prior: dict[str, dict],
    tables: dict[str, pd.DataFrame],
    conditions: pd.Series,
    mwu_df: pd.DataFrame,
) -> pd.DataFrame | None:
    include_ensemble, common_only = run
    delong_priors = PRIORS if include_ensemble else BASE_PRIORS
    run_label = delong_run_label(include_ensemble, common_only)
    if (
        dataset_name
        not in dataset_names(params_by_prior, delong_priors, common_only=common_only)
        or mwu_df.empty
    ):
        return None
    print(f"\n{'=' * 80}\nDeLong {dataset_name} [{run_label}]\n{'=' * 80}")

    available = [p for p in delong_priors if dataset_name in params_by_prior[p]]
    if common_only and len(available) != len(delong_priors):
        missing = sorted(set(delong_priors) - set(available))
        print(
            f"Skipping {dataset_name}: missing priors for common-TF DeLong: {missing}"
        )
        return None
    if not available:
        print(f"Skipping {dataset_name}: no selected DeLong priors available")
        return None

    tf_sets = [
        set(params_by_prior[p][dataset_name]["common_perturbed_tfs"]) for p in available
    ]
    tf_list = sorted((set.intersection if common_only else set.union)(*tf_sets))
    if not tf_list:
        tf_msg = "common" if common_only else "available"
        print(f"Skipping {dataset_name}: no {tf_msg} TFs across selected priors")
        return None
    is_activation = bool(params_by_prior[available[0]][dataset_name]["is_activation"])

    wanted = delong_priors if common_only else available
    missing = [prior for prior in wanted if prior not in tables]
    if common_only and missing:
        print(f"Skipping {dataset_name}: missing score file for {missing[0]}")
        return None
    prior_scores = {prior: tables[prior] for prior in wanted if prior in tables}
    if not prior_scores:
        print(f"Skipping {dataset_name}: no selected prior score files loaded")
        return None

    shared_cells = conditions.index
    for table in prior_scores.values():
        shared_cells = shared_cells.intersection(table.index)
    if len(shared_cells) == 0:
        print(
            f"Skipping {dataset_name}: no shared cells across AnnData and score files"
        )
        return None

    return priors_delong_for_dataset(
        dataset_name,
        tf_list,
        is_activation,
        conditions.loc[shared_cells],
        {
            prior: table.loc[shared_cells, tf_list]
            for prior, table in prior_scores.items()
        },
        mwu_df,
        delong_priors,
        run_label,
        common_only,
    )


def compare_scenic(datasets: list[str] | None = None) -> None:
    import scenic

    delong_cols = delong_columns("Method")
    for comparison in scenic.COMPARISONS:
        all_mwu, all_delong = [], []
        for dataset in scenic.selected_datasets(datasets):
            print(f"\n{dataset}")
            conditions, scores, tfs = scenic.load_dataset(dataset, comparison)
            params = {**scenic.DATASETS[dataset], "common_perturbed_tfs": tfs}
            mwu = compute_mwu_for_dataset(
                dataset,
                params,
                conditions,
                scores,
                groups=list(scores),
                group_col="Method",
            )
            delong = compute_delong_top2_for_dataset(
                dataset,
                params,
                conditions,
                scores,
                mwu,
                group_col="Method",
                empty_columns=delong_cols,
            )
            all_mwu.append(mwu)
            all_delong.append(delong)

        mwu = (
            pd.concat(all_mwu, ignore_index=True)
            if all_mwu
            else pd.DataFrame(columns=mwu_columns("Method"))
        )
        raw = (
            pd.concat(all_delong, ignore_index=True)
            if all_delong
            else pd.DataFrame(columns=delong_cols)
        )
        delong = correct_delong_by_dataset(raw, columns=delong_cols)
        summary = make_performance_summary(
            mwu,
            delong,
            groups=list(scenic.comparison_methods(comparison)),
            group_col="Method",
        )

        out_dir = scenic.result_directory(comparison, "statistics")
        scenic.write_table(mwu, out_dir / "mwu_tests.tsv")
        scenic.write_table(delong, out_dir / "delong_comparisons.tsv")
        scenic.write_table(summary, out_dir / "performance_summary.tsv")
