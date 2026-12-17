import numpy as np
import pandas as pd
from common import (
    AUCELL_METHODS,
    DIRECTIONS,
    FILES,
    control_cells,
    read_ground_truth,
    read_scores,
)
from scipy import stats
from sklearn.metrics import auc, roc_auc_score, roc_curve
from reproduce.scrna_seq.scripts.stat_tests import (
    apply_fdr_bh,
    bh_correct_by_method,
    delong_roc_test,
    mann_whitney_perturbed_vs_control,
)

MWU_ALPHA = 0.1
DELONG_ALPHA = 0.1
MIN_PVALUE = 1e-300
COUNTS = ["MWU_Tests", "MWU_Significant", "Best_Count_DeLong_Significant"]

MWU_COLS = [
    "Dataset",
    "Seed",
    "Direction",
    "TF",
    "Mean_Effect_Factor",
    "N_Targets",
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
    "Seed",
    "Direction",
    "TF",
    "Mean_Effect_Factor",
    "N_Targets",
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


REFERENCE = "z-aggregate"
REFERENCE_BETTER = "reference better"
COMPARED_BETTER = "compared better"
NO_DIFFERENCE = "no significant difference"
PAIRWISE_COUNTS = ["Pairs", "Reference_Better", "No_Difference", "Compared_Better"]

PAIRWISE_COLS = [
    "Dataset",
    "Seed",
    "Direction",
    "TF",
    "Mean_Effect_Factor",
    "N_Targets",
    "Reference",
    "Method",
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


def load_run(run, methods):
    ground_truth = read_ground_truth(run["data_dir"])
    effects = pd.read_csv(
        run["data_dir"] / FILES["tf_effects"], sep="\t", index_col="TF"
    ).reindex(ground_truth.columns)

    scores = {}
    for method in methods:
        table = read_scores(run["score_dir"], method)
        if table is None:
            table = pd.DataFrame(index=ground_truth.index, dtype=float)
        scores[method] = (
            table.apply(pd.to_numeric, errors="coerce")
            .replace([np.inf, -np.inf], np.nan)
            .reindex(index=ground_truth.index, columns=ground_truth.columns)
        )

    return ground_truth, effects, scores


def compute_mwu(dataset, ground_truth, scores, direction, methods):
    controls = control_cells(ground_truth)
    if len(controls) < 2:
        raise ValueError("Need at least two control cells.")

    rows = []
    for tf in ground_truth.columns:
        states = ground_truth[tf]
        perturbed_cells = states.index[states.eq(direction)]
        if len(perturbed_cells) < 2:
            continue

        for method in methods:
            result = mann_whitney_perturbed_vs_control(
                series_scores=scores[method][tf],
                perturbed_cells=perturbed_cells,
                control_cells=controls,
                is_activation=direction == 1,
                min_pvalue=MIN_PVALUE,
            )
            if result is not None:
                rows.append({"Dataset": dataset, "TF": tf, "Method": method, **result})

    if not rows:
        return pd.DataFrame(columns=["Dataset", "TF", "Method"])

    return bh_correct_by_method(
        pd.DataFrame(rows),
        methods=methods,
        method_col="Method",
        alpha=MWU_ALPHA,
        min_pvalue=MIN_PVALUE,
    )


def build_score_matrix(tf, eval_cells, scores, y_true):
    score_mat = pd.DataFrame(index=eval_cells)
    for method, table in scores.items():
        column = table[tf].reindex(eval_cells)
        valid = column.notna()
        if (valid & y_true.eq(1)).sum() < 2 or (valid & y_true.eq(0)).sum() < 2:
            continue
        score_mat[method] = column

    return score_mat.dropna(axis=0, how="any")


def rank_auc_scores(y, score_mat):
    results = []
    for method in score_mat.columns:
        pred = score_mat[method].to_numpy(dtype=float)
        results.append(
            {"name": method, "auc": float(roc_auc_score(y, pred)), "pred": pred}
        )
    return sorted(results, key=lambda item: item["auc"], reverse=True)


def compute_delong(dataset, ground_truth, scores, direction, mwu_df):
    if mwu_df.empty:
        return pd.DataFrame()

    mwu_lookup = mwu_df.set_index(["TF", "Method"])
    controls = control_cells(ground_truth)
    rows = []
    for tf in ground_truth.columns:
        states = ground_truth[tf]
        eval_cells = states.index[states.eq(direction)].append(controls)
        y_true = states.loc[eval_cells].eq(direction).astype(int)
        if y_true.nunique() < 2:
            continue

        score_mat = build_score_matrix(tf, eval_cells, scores, y_true)
        if score_mat.shape[1] < 2 or score_mat.empty:
            continue

        y = y_true.loc[score_mat.index].to_numpy(dtype=int)
        if (y == 1).sum() < 2 or (y == 0).sum() < 2:
            continue

        results = rank_auc_scores(y, direction * score_mat)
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

        top_key, second_key = (tf, top1["name"]), (tf, top2["name"])
        if top_key not in mwu_lookup.index:
            continue
        if not bool(mwu_lookup.loc[top_key, "Significant_FDR_BH"]):
            continue

        if second_key in mwu_lookup.index:
            second_adj = float(mwu_lookup.loc[second_key, "Adjusted_P_Value"])
            second_sig = bool(mwu_lookup.loc[second_key, "Significant_FDR_BH"])
        else:
            second_adj, second_sig = np.nan, False

        _, _, z, p = delong_roc_test(y, top1["pred"], top2["pred"])

        rows.append(
            {
                "Dataset": dataset,
                "TF": tf,
                "DeLong_Unavailable_Methods": ";".join(
                    name for name in scores if name not in score_mat.columns
                ),
                "Top_Method": top1["name"],
                "Top_ROC_AUC": top1["auc"],
                "Top_MWU_Adjusted_P_Value": float(
                    mwu_lookup.loc[top_key, "Adjusted_P_Value"]
                ),
                "Top_MWU_Significant_FDR_BH": True,
                "Top_N_Cells": int(len(y)),
                "Top_N_Pos": int(y.sum()),
                "Top_N_Control": int(len(y) - y.sum()),
                "Second_Method": top2["name"],
                "Second_ROC_AUC": top2["auc"],
                "Second_Method_Rank": second_rank,
                "AUCell_RunnerUp_Skipped": skipped is not None,
                "Skipped_Method": skipped["name"] if skipped is not None else "",
                "Skipped_ROC_AUC": skipped["auc"] if skipped is not None else np.nan,
                "Second_MWU_Adjusted_P_Value": second_adj,
                "Second_MWU_Significant_FDR_BH": second_sig,
                "AUC_Diff": float(top1["auc"] - top2["auc"]),
                "DeLong_Z": z,
                "DeLong_P_Value": p,
            }
        )

    if not rows:
        return pd.DataFrame()

    delong = apply_fdr_bh(
        pd.DataFrame(rows),
        p_col="DeLong_P_Value",
        adjusted_col="DeLong_P_Value_FDR_BH",
        significant_col="DeLong_Significant_FDR_BH",
        alpha=DELONG_ALPHA,
    )
    delong["DeLong_Significant_FDR_BH"] = (
        delong["DeLong_Significant_FDR_BH"].fillna(False).astype(bool)
    )
    return delong


def compute_pairwise(dataset, ground_truth, scores, direction, mwu_df):
    if mwu_df.empty or REFERENCE not in scores:
        return pd.DataFrame()

    significant = set(
        mwu_df.loc[
            mwu_df["Significant_FDR_BH"].astype(bool), ["TF", "Method"]
        ].itertuples(index=False, name=None)
    )
    controls = control_cells(ground_truth)
    rows = []
    for tf in ground_truth.columns:
        states = ground_truth[tf]
        cells = states.index[states.eq(direction)].append(controls)
        y_all = states.loc[cells].eq(direction).to_numpy(dtype=int)
        reference = direction * scores[REFERENCE].loc[cells, tf].to_numpy(dtype=float)
        for method, table in scores.items():
            if method == REFERENCE or not (
                (tf, REFERENCE) in significant or (tf, method) in significant
            ):
                continue
            other = direction * table.loc[cells, tf].to_numpy(dtype=float)
            shared = np.isfinite(reference) & np.isfinite(other)
            y = y_all[shared]
            if y.sum() < 2 or (1 - y).sum() < 2:
                continue

            _, _, z, p = delong_roc_test(y, reference[shared], other[shared])
            auc_reference = roc_auc_score(y, reference[shared])
            auc_compared = roc_auc_score(y, other[shared])
            rows.append(
                {
                    "Dataset": dataset,
                    "TF": tf,
                    "Reference": REFERENCE,
                    "Method": method,
                    "N_Pos": int(y.sum()),
                    "N_Control": int((1 - y).sum()),
                    "MWU_Significant_Reference": (tf, REFERENCE) in significant,
                    "MWU_Significant_Compared": (tf, method) in significant,
                    "ROC_AUC_Reference": auc_reference,
                    "ROC_AUC_Compared": auc_compared,
                    "AUC_Diff": auc_reference - auc_compared,
                    "DeLong_Z": z,
                    "DeLong_P_Value": p,
                }
            )

    if not rows:
        return pd.DataFrame()

    pairs = pd.concat(
        [
            apply_fdr_bh(
                frame,
                p_col="DeLong_P_Value",
                adjusted_col="DeLong_P_Value_FDR_BH",
                significant_col="DeLong_Significant_FDR_BH",
                alpha=DELONG_ALPHA,
            )
            for _, frame in pd.DataFrame(rows).groupby("Method", sort=False)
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
    return pairs


def annotate(table, seed, task, effects, columns):
    if table.empty:
        return pd.DataFrame(columns=columns)

    table = table.assign(
        Seed=seed,
        Direction=task,
        Mean_Effect_Factor=table["TF"].map(effects["Mean_Effect_Factor"]),
        N_Targets=table["TF"].map(effects["N_Targets"]),
    )
    return table[columns]


def concat_tables(tables, columns):
    return pd.concat(
        [table for table in tables if not table.empty]
        or [pd.DataFrame(columns=columns)],
        ignore_index=True,
    )


def analyze_run(run, methods, verbose=True):
    seed = run["seed"]
    ground_truth, effects, scores = load_run(run, methods)
    all_mwu, all_delong, all_pairs = [], [], []

    for direction, task, _ in DIRECTIONS:
        dataset = f"seed={seed}_{task}"
        mwu = compute_mwu(dataset, ground_truth, scores, direction, methods)
        delong = compute_delong(dataset, ground_truth, scores, direction, mwu)
        pairs = compute_pairwise(dataset, ground_truth, scores, direction, mwu)
        all_mwu.append(annotate(mwu, seed, task, effects, MWU_COLS))
        all_delong.append(annotate(delong, seed, task, effects, DELONG_COLS))
        all_pairs.append(annotate(pairs, seed, task, effects, PAIRWISE_COLS))
        if verbose:
            print(
                f"{dataset}: {int(mwu['Significant_FDR_BH'].sum())} MWU-significant "
                f"method–TF pairs, {len(delong)} DeLong comparisons"
            )

    return (
        concat_tables(all_mwu, MWU_COLS),
        concat_tables(all_delong, DELONG_COLS),
        concat_tables(all_pairs, PAIRWISE_COLS),
    )


def summarize_by_dataset(mwu, delong, methods):
    keys = ["Seed", "Direction"]
    datasets = mwu[keys].drop_duplicates()
    grid = datasets.merge(pd.DataFrame({"Method": methods}), how="cross")

    mwu_summary = mwu.groupby([*keys, "Method"], as_index=False).agg(
        MWU_Tests=("TF", "size"),
        MWU_Significant=("Significant_FDR_BH", "sum"),
        MWU_Median_ROC_AUC=("ROC_AUC", "median"),
    )
    summary = grid.merge(mwu_summary, on=[*keys, "Method"], how="left")

    if delong.empty:
        top = pd.DataFrame(columns=[*keys, "Method"])
        second = pd.DataFrame(columns=[*keys, "Method"])
    else:
        top = (
            delong.groupby([*keys, "Top_Method"], as_index=False)
            .agg(
                DeLong_Top2_Tests=("TF", "size"),
                Best_Count_DeLong_Significant=("DeLong_Significant_FDR_BH", "sum"),
                Median_AUC_Diff=("AUC_Diff", "median"),
            )
            .rename(columns={"Top_Method": "Method"})
        )
        second = (
            delong.groupby([*keys, "Second_Method"], as_index=False)
            .agg(Second_Method_Count=("TF", "size"))
            .rename(columns={"Second_Method": "Method"})
        )

    summary = summary.merge(top, on=[*keys, "Method"], how="left").merge(
        second, on=[*keys, "Method"], how="left"
    )
    counts = [
        "MWU_Tests",
        "MWU_Significant",
        "DeLong_Top2_Tests",
        "Best_Count_DeLong_Significant",
        "Second_Method_Count",
    ]
    for column in counts:
        if column not in summary:
            summary[column] = 0
        summary[column] = summary[column].fillna(0).astype(int)

    return summary


def summarize_across_seeds(by_dataset):
    both = (
        by_dataset.groupby(["Seed", "Method"], as_index=False)[COUNTS]
        .sum()
        .assign(Direction="both")
    )
    table = pd.concat([by_dataset, both], ignore_index=True)

    summary = table.groupby(["Direction", "Method"]).agg(
        Seeds=("Seed", "nunique"),
        **{
            f"{column}_{stat}": (column, stat)
            for column in COUNTS
            for stat in ("mean", "std", "sum")
        },
    )
    order = {"activated": 0, "inhibited": 1, "both": 2}
    return (
        summary.reset_index()
        .sort_values(
            ["Direction", "Best_Count_DeLong_Significant_sum", "MWU_Significant_sum"],
            key=lambda col: col.map(order) if col.name == "Direction" else col,
            ascending=[True, False, False],
        )
        .reset_index(drop=True)
    )


def summarize_pairwise(pairs, mwu, methods):
    keys = ["Seed", "Direction"]
    alternatives = [method for method in methods if method != REFERENCE]
    grid = (
        mwu[keys]
        .drop_duplicates()
        .merge(pd.DataFrame({"Method": alternatives}), how="cross")
    )
    outcome = pairs["Outcome"]
    counts = (
        pairs.assign(
            Pairs=1,
            Reference_Better=outcome.eq(REFERENCE_BETTER),
            No_Difference=outcome.eq(NO_DIFFERENCE),
            Compared_Better=outcome.eq(COMPARED_BETTER),
        )
        .groupby([*keys, "Method"], as_index=False)[PAIRWISE_COUNTS]
        .sum()
    )
    by_seed = grid.merge(counts, on=[*keys, "Method"], how="left")
    by_seed[PAIRWISE_COUNTS] = by_seed[PAIRWISE_COUNTS].fillna(0).astype(int)
    by_seed.insert(2, "Reference", REFERENCE)

    summary = (
        by_seed.groupby(["Direction", "Reference", "Method"], sort=False)
        .agg(
            Seeds=("Seed", "nunique"),
            **{
                f"{column}_{stat}": (column, stat)
                for column in PAIRWISE_COUNTS
                for stat in ("mean", "std", "sum")
            },
        )
        .reset_index()
    )
    auc = (
        pairs.groupby(["Direction", "Method"])[
            ["ROC_AUC_Reference", "ROC_AUC_Compared", "AUC_Diff"]
        ]
        .mean()
        .add_prefix("Mean_")
        .reset_index()
    )
    return by_seed, summary.merge(auc, on=["Direction", "Method"], how="left")


def run_statistics(runs, methods):
    methods = list(methods)
    tested = [analyze_run(run, methods) for run in runs]
    mwu = concat_tables([mwu for mwu, _, _ in tested], MWU_COLS)
    delong = concat_tables([delong for _, delong, _ in tested], DELONG_COLS)
    pairs = concat_tables([pairs for _, _, pairs in tested], PAIRWISE_COLS)
    by_dataset = summarize_by_dataset(mwu, delong, methods)
    pairs_by_seed, pairs_summary = summarize_pairwise(pairs, mwu, methods)

    return {
        "mwu_tests": mwu,
        "delong_comparisons": delong,
        "performance_summary_by_seed": by_dataset,
        "performance_summary": summarize_across_seeds(by_dataset),
        "z_aggregate_vs_rest/pairwise_delong": pairs,
        "z_aggregate_vs_rest/pairwise_summary_by_seed": pairs_by_seed,
        "z_aggregate_vs_rest/pairwise_summary": pairs_summary,
    }


def summarize_sweep(mwu, delong, methods):
    by_seed = []
    for value, mwu_value in mwu.groupby("Value", sort=True):
        delong_value = (
            delong.loc[delong["Value"].eq(value)] if not delong.empty else delong
        )
        by_seed.append(
            summarize_by_dataset(mwu_value, delong_value, methods).assign(Value=value)
        )
    by_seed = pd.concat(by_seed, ignore_index=True)
    by_seed.insert(0, "Value", by_seed.pop("Value"))
    by_seed.insert(0, "Parameter", mwu["Parameter"].iloc[0])
    by_seed.insert(0, "Sweep", mwu["Sweep"].iloc[0])

    keys = ["Sweep", "Parameter", "Value", "Direction", "Method"]
    grouped = by_seed.groupby(keys, sort=False)[COUNTS]
    summary = grouped.mean().add_suffix("_mean")
    summary = summary.join(grouped.std(ddof=1).add_suffix("_std"))
    seeds = by_seed.groupby(keys, sort=False)["Seed"].nunique().rename("Seeds")
    summary = summary.join(seeds)
    t_crit = stats.t.ppf(0.975, (summary["Seeds"] - 1).clip(lower=1))
    for column in COUNTS:
        half = t_crit * summary[f"{column}_std"] / summary["Seeds"].pow(0.5)
        summary[f"{column}_ci95"] = half.where(summary["Seeds"] > 1)
    summary = summary.reset_index().sort_values(
        ["Value", "Direction", "MWU_Significant_mean"],
        ascending=[True, True, False],
    )
    return by_seed, summary


def pooled_roc(ground_truth, scores, direction):
    controls = control_cells(ground_truth)
    rows = []
    for method, table in scores.items():
        if method in AUCELL_METHODS:
            table = table.dropna()

        cells = ground_truth.index.intersection(table.index)
        tfs = ground_truth.columns.intersection(table.columns)
        states = ground_truth.loc[cells, tfs].to_numpy()
        is_control = cells.isin(controls)[:, None]
        keep = ((states == direction) | is_control).ravel()
        y_true = (states.ravel()[keep] == direction).astype(int)
        if not y_true.any() or y_true.all():
            continue

        y_score = direction * table.loc[cells, tfs].to_numpy().ravel()[keep]
        fpr, tpr, _ = roc_curve(y_true, y_score)
        rows.append(
            {
                "Method": method,
                "ROC_AUC": auc(fpr, tpr),
                "N_Cells": len(cells),
                "N_TFs": len(tfs),
                "N_Pos": int(y_true.sum()),
                "N_Neg": int(len(y_true) - y_true.sum()),
            }
        )
    return rows
