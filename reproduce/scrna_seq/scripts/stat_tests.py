import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import mannwhitneyu, rankdata
from sklearn.metrics import roc_auc_score
from statsmodels.stats.multitest import multipletests


def _select_numeric_scores(series_scores: pd.Series, cells: pd.Index) -> pd.Series:
    valid_cells = cells[cells.isin(series_scores.index)]
    values = pd.to_numeric(series_scores.loc[valid_cells], errors="coerce")
    return values.replace([np.inf, -np.inf], np.nan).dropna()


def mann_whitney_values(
    vals_pert: np.ndarray,
    vals_ctrl: np.ndarray,
    is_activation: bool,
    min_pvalue: float = 1e-300,
) -> dict | None:
    n_pert = int(len(vals_pert))
    n_ctrl = int(len(vals_ctrl))
    if n_pert < 2 or n_ctrl < 2:
        return None

    alternative = "greater" if is_activation else "less"
    try:
        u_stat, p_value = mannwhitneyu(vals_pert, vals_ctrl, alternative=alternative)
    except Exception:
        return None

    p_value = float(np.clip(p_value, min_pvalue, 1.0))
    return {
        "N_Pert": n_pert,
        "N_Control": n_ctrl,
        "U_Stat": float(u_stat),
        "MWU_AUC_Effect": float(u_stat / (n_pert * n_ctrl)),
        "P_Value": p_value,
        "Mean_Diff": float(pd.Series(vals_pert).mean() - pd.Series(vals_ctrl).mean()),
        "Score": float(-np.log(p_value)),
        **roc_auc_values(vals_pert, vals_ctrl, is_activation),
    }


def mann_whitney_perturbed_vs_control(
    series_scores: pd.Series,
    perturbed_cells: pd.Index,
    control_cells: pd.Index,
    is_activation: bool,
    min_pvalue: float = 1e-300,
) -> dict | None:
    return mann_whitney_values(
        _select_numeric_scores(series_scores, perturbed_cells).to_numpy(dtype=float),
        _select_numeric_scores(series_scores, control_cells).to_numpy(dtype=float),
        is_activation,
        min_pvalue,
    )


def bh_correct_by_method(
    df: pd.DataFrame,
    methods: list[str],
    alpha: float = 0.1,
    p_col: str = "P_Value",
    method_col: str = "Method",
    adjusted_col: str = "Adjusted_P_Value",
    significant_col: str = "Significant_FDR_BH",
    min_pvalue: float = 1e-300,
) -> pd.DataFrame:
    out = df.copy()
    out[p_col] = pd.to_numeric(out[p_col], errors="coerce").clip(
        lower=min_pvalue, upper=1.0
    )
    out[adjusted_col] = np.nan
    out[significant_col] = False

    for method in methods:
        mask = out[method_col].eq(method) & out[p_col].notna()
        if not mask.any():
            continue

        reject, adj, _, _ = multipletests(
            out.loc[mask, p_col].to_numpy(float), alpha=alpha, method="fdr_bh"
        )
        out.loc[mask, adjusted_col] = adj
        out.loc[mask, significant_col] = reject

    return out


def apply_fdr_bh(
    df: pd.DataFrame,
    p_col: str,
    adjusted_col: str,
    significant_col: str,
    alpha: float = 0.1,
) -> pd.DataFrame:
    out = df.copy()
    out[p_col] = pd.to_numeric(out[p_col], errors="coerce")
    out[adjusted_col] = np.nan
    out[significant_col] = False

    mask = out[p_col].notna()
    if mask.any():
        reject, adj, _, _ = multipletests(
            out.loc[mask, p_col].to_numpy(float), alpha=alpha, method="fdr_bh"
        )
        out.loc[mask, adjusted_col] = adj
        out.loc[mask, significant_col] = reject

    return out


def compute_midrank(x: np.ndarray) -> np.ndarray:
    return rankdata(np.asarray(x, dtype=float), method="average")


def fast_delong(
    predictions_sorted_transposed: np.ndarray, label_1_count: int
) -> tuple[np.ndarray, np.ndarray]:
    m = int(label_1_count)
    n = predictions_sorted_transposed.shape[1] - m
    if m <= 0 or n <= 0:
        raise ValueError(
            "DeLong requires at least one positive and one negative sample."
        )

    pos = predictions_sorted_transposed[:, :m]
    neg = predictions_sorted_transposed[:, m:]
    k = predictions_sorted_transposed.shape[0]

    tx = np.zeros((k, m), dtype=float)
    ty = np.zeros((k, n), dtype=float)
    tz = np.zeros((k, m + n), dtype=float)

    for r in range(k):
        tx[r] = compute_midrank(pos[r])
        ty[r] = compute_midrank(neg[r])
        tz[r] = compute_midrank(predictions_sorted_transposed[r])

    aucs = tz[:, :m].sum(axis=1) / (m * n) - (m + 1.0) / (2.0 * n)
    v01 = (tz[:, :m] - tx) / n
    v10 = 1.0 - (tz[:, m:] - ty) / m
    cov = np.atleast_2d(np.cov(v01)) / m + np.atleast_2d(np.cov(v10)) / n

    return aucs, cov


def delong_roc_test(
    y_true: np.ndarray,
    pred1: np.ndarray,
    pred2: np.ndarray,
    var_epsilon: float = 1e-12,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    y_true = np.asarray(y_true).astype(int)
    pred1 = np.asarray(pred1, dtype=float)
    pred2 = np.asarray(pred2, dtype=float)

    keep = np.isfinite(pred1) & np.isfinite(pred2)
    y_true, pred1, pred2 = y_true[keep], pred1[keep], pred2[keep]

    if not np.array_equal(np.unique(y_true), np.array([0, 1])):
        raise ValueError("y_true must contain exactly labels 0 and 1.")

    n_pos = int(np.sum(y_true == 1))
    n_neg = int(np.sum(y_true == 0))
    if n_pos < 2 or n_neg < 2:
        return np.array([np.nan, np.nan]), np.full((2, 2), np.nan), np.nan, np.nan

    order = np.argsort(-y_true)
    preds_sorted = np.vstack([pred1[order], pred2[order]])
    aucs, cov = fast_delong(preds_sorted, n_pos)

    auc_diff = aucs[0] - aucs[1]
    var = cov[0, 0] + cov[1, 1] - 2.0 * cov[0, 1]
    if var < 0 and abs(var) < var_epsilon:
        var = 0.0

    if var <= var_epsilon:
        if abs(auc_diff) <= var_epsilon:
            return aucs, cov, 0.0, 1.0
        return aucs, cov, np.nan, np.nan

    z = float(auc_diff / np.sqrt(var))
    p_value = float(2.0 * stats.norm.sf(abs(z)))

    return aucs, cov, z, p_value


def roc_auc_values(
    pert_scores: np.ndarray, ctrl_scores: np.ndarray, is_activation: bool
) -> dict:
    if len(pert_scores) == 0 or len(ctrl_scores) == 0:
        return {"ROC_AUC": np.nan}

    y_true = np.r_[np.ones(len(pert_scores)), np.zeros(len(ctrl_scores))]
    y_score = np.r_[pert_scores, ctrl_scores].astype(float)
    if not is_activation:
        y_score = -y_score

    keep = np.isfinite(y_score)
    y_true = y_true[keep]
    y_score = y_score[keep]
    if np.unique(y_true).size < 2:
        return {"ROC_AUC": np.nan}
    return {"ROC_AUC": float(roc_auc_score(y_true, y_score))}


def compute_roc_metrics_perturbed_vs_control(
    series_scores: pd.Series,
    perturbed_cells: pd.Index,
    control_cells: pd.Index,
    is_activation: bool,
) -> dict:
    return roc_auc_values(
        _select_numeric_scores(series_scores, perturbed_cells).to_numpy(dtype=float),
        _select_numeric_scores(series_scores, control_cells).to_numpy(dtype=float),
        is_activation,
    )
