import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scanpy as sc
from anndata import AnnData
from scipy import stats
from scipy.stats import mannwhitneyu
from sklearn.metrics import roc_auc_score
from statsmodels.stats.multitest import multipletests

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from reproduce.scrna_seq.scripts.score_names import method_identifier  # noqa: E402
from src.preprocessing import (  # noqa: E402
    BUNDLED_PRIOR_DIR,
    compute_network_weights as compute_network_weights,
)
from src.preprocessing import preprocess_adata as preprocess_adata  # noqa: E402
from src.WeightType import WeightType as WeightType  # noqa: E402

ACTIVATED_DATASETS = {"TianKampmann2021_CRISPRa", "NormanWeissman2019_filtered"}
ANALYSIS_DIR = Path(__file__).resolve().parent.parent
COMMON_TF_DIR = ANALYSIS_DIR / "common_tfs"
CONTROL_RE = re.compile(
    r"^(?:control|ctrl|negctrl|negative[_ -]?control|non[_ -]?targeting|ntc|nt)$",
    re.IGNORECASE,
)
GUIDE_RE = re.compile(r"^(?:g\d+|\d+)$", re.IGNORECASE)


def score_filename(dataset: str, method: str, prior: str, weight: str) -> str:
    return f"{dataset}_{method_identifier(method, prior, weight)}.parquet"


def save_tsv(df: pd.DataFrame, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, sep="\t", index=False)
    print(f"saved: {path}")


def normalize_index(index) -> pd.Index:
    return pd.Index(index.astype(str)).str.strip()


def read_adata_file(gene_exp_file: str, is_cells_x_genes: bool = True) -> AnnData:
    if not os.path.exists(gene_exp_file):
        raise FileNotFoundError(f"File not found: {gene_exp_file}")

    _, ext = os.path.splitext(gene_exp_file)
    ext = ext.lower()

    # Handle H5AD (Native AnnData)
    if ext == ".h5ad":
        adata = sc.read_h5ad(gene_exp_file)

    # Handle Text Formats (CSV/TSV)
    elif ext in [".csv", ".tsv", ".txt"]:
        sep = "\t" if ext in [".tsv", ".txt"] else ","
        try:
            df = pd.read_csv(gene_exp_file, sep=sep, index_col=0)
        except Exception as e:
            raise ValueError(f"Could not parse file: {e}")

        if not is_cells_x_genes:
            df = df.T
        adata = sc.AnnData(df)
    else:
        raise ValueError(f"Unsupported format: {ext}")

    print(f"--- Data loaded successfully. Shape: {adata.shape}")
    return adata


def get_single_perturbation(label):
    def is_control_token(s: str) -> bool:
        return bool(CONTROL_RE.fullmatch(str(s).strip()))

    if pd.isna(label):
        return None

    label = str(label).strip()
    if not label or label.lower() == "nan":
        return None

    # Remove trailing guide ID like _g1 or _1 for whole-label control cases
    label_no_guide = re.sub(r"_(?:g\d+|\d+)$", "", label, flags=re.IGNORECASE)

    if is_control_token(label_no_guide):
        return "control"

    parts = label.split("_")

    if len(parts) == 1:
        return re.sub(r"g\d+$", "", parts[0], flags=re.IGNORECASE)

    if len(parts) != 2:
        return None

    p1, p2 = parts
    if GUIDE_RE.fullmatch(p2):
        base = re.sub(r"g\d+$", "", p1, flags=re.IGNORECASE)
        return "control" if is_control_token(base) else base

    p1_ctrl = is_control_token(p1)
    p2_ctrl = is_control_token(p2)

    if p1_ctrl and p2_ctrl:
        return "control"
    if p1_ctrl and not p2_ctrl:
        return p2
    if p2_ctrl and not p1_ctrl:
        return p1
    if p1 == p2:
        return p1

    return None


def read_prior_network_file(prior_type: str) -> pd.DataFrame:
    prior_files = {
        "causalpath": BUNDLED_PRIOR_DIR / "causalpath.tsv",
        "collectri": BUNDLED_PRIOR_DIR / "collectri.tsv",
        "dorothea": BUNDLED_PRIOR_DIR / "dorothea.tsv",
        "ensemble": BUNDLED_PRIOR_DIR / "ensemble.tsv",
    }

    if prior_type in prior_files:
        prior_file = prior_files[prior_type]
    elif Path(prior_type).is_file():
        prior_file = Path(prior_type)
    else:
        raise ValueError(
            f"Unsupported prior_type: {prior_type}. "
            f"Use causalpath, collectri, dorothea, ensemble, "
            f"or provide a valid file path."
        )
    sep = "\t" if prior_file.suffix.lower() in [".tsv", ".txt"] else ","
    with open(prior_file, "r") as f:
        first_line = f.readline().lower().strip()

    has_header = ("source" in first_line and "target" in first_line) or (
        "tf" in first_line and "gene" in first_line
    )

    if has_header:
        df = pd.read_csv(prior_file, sep=sep)
        df.columns = (
            df.columns.astype(str)
            .str.lower()
            .str.strip()
            .str.replace(" ", "_", regex=False)
        )

        df = df.rename(
            columns={
                "tf": "source",
                "regulator": "source",
                "gene": "target",
                "target_gene": "target",
                "mor": "interaction",
                "mode": "interaction",
                "direction": "interaction",
                "effect": "interaction",
                "sign": "interaction",
            }
        )
        if "interaction" not in df.columns and "weight" in df.columns:
            df = df.rename(columns={"weight": "interaction"})

    else:
        df = pd.read_csv(prior_file, sep=sep, header=None)
        if df.shape[1] == 3:
            df.columns = ["source", "interaction", "target"]
        elif df.shape[1] >= 4:
            df = df.iloc[:, :4]
            df.columns = ["source", "interaction", "target", "weight"]
        else:
            raise ValueError(
                f"Unexpected prior file format. "
                f"Expected 3 or 4 columns, got {df.shape[1]}."
            )

    required_cols = {"source", "interaction", "target"}
    if not required_cols.issubset(df.columns):
        raise ValueError(f"Missing required columns. Found columns: {list(df.columns)}")

    interaction_map = {
        "upregulates-expression": 1,
        "downregulates-expression": -1,
        "upregulates": 1,
        "downregulates": -1,
    }

    interaction = df["interaction"]

    if interaction.dtype == "object":
        normalized = interaction.astype(str).str.lower().str.strip()
        interaction = normalized.map(interaction_map).where(
            normalized.isin(interaction_map), normalized
        )

    interaction = pd.to_numeric(interaction, errors="coerce")
    interaction = np.sign(interaction)
    interaction = pd.Series(interaction, index=df.index).replace(0, np.nan)

    df["interaction"] = interaction

    df["source"] = df["source"].astype(str).str.strip()
    df["target"] = df["target"].astype(str).str.strip()

    cols_to_keep = ["source", "interaction", "target"]

    if "weight" in df.columns:
        df["weight"] = pd.to_numeric(df["weight"], errors="coerce")
        cols_to_keep.append("weight")

    df = df[cols_to_keep]
    df = df.dropna(subset=["source", "interaction", "target"])
    df = df[
        (df["source"] != "")
        & (df["target"] != "")
        & (df["source"].str.lower() != "nan")
        & (df["target"].str.lower() != "nan")
    ]
    df["interaction"] = df["interaction"].astype(int)
    df = df.drop_duplicates().reset_index(drop=True)

    return df


def load_adata_files_with_params(prior_type: str) -> dict[str, dict]:
    prior_file_path = COMMON_TF_DIR / f"common_tfs_{prior_type}.tsv"
    if not prior_file_path.is_file():
        raise FileNotFoundError(f"Common-TF table not found: {prior_file_path}")

    df = pd.read_csv(prior_file_path, sep="\t")

    adata_files_with_params = {}
    for row in df.itertuples(index=False):
        dataset_name = str(row.dataset).strip()
        common_tfs_value = row.common_tfs

        if pd.isna(common_tfs_value):
            common_tfs = []
        else:
            common_tfs = [
                tf.strip() for tf in str(common_tfs_value).split(";") if tf.strip()
            ]

        adata_files_with_params[dataset_name] = {
            "is_activation": dataset_name in ACTIVATED_DATASETS,
            "common_perturbed_tfs": common_tfs,
        }

    return adata_files_with_params


def _select_numeric_scores(series_scores: pd.Series, cells: pd.Index) -> pd.Series:
    valid_cells = cells[cells.isin(series_scores.index)]
    values = pd.to_numeric(series_scores.loc[valid_cells], errors="coerce")
    return values.replace([np.inf, -np.inf], np.nan).dropna()


def mann_whitney_perturbed_vs_control(
    series_scores: pd.Series,
    perturbed_cells: pd.Index,
    control_cells: pd.Index,
    is_activation: bool,
    min_pvalue: float = 1e-300,
) -> dict | None:
    vals_pert = _select_numeric_scores(series_scores, perturbed_cells)
    vals_ctrl = _select_numeric_scores(series_scores, control_cells)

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
    roc_metrics = compute_roc_metrics_perturbed_vs_control(
        series_scores=series_scores,
        perturbed_cells=perturbed_cells,
        control_cells=control_cells,
        is_activation=is_activation,
    )

    return {
        "N_Pert": n_pert,
        "N_Control": n_ctrl,
        "U_Stat": float(u_stat),
        "MWU_AUC_Effect": float(u_stat / (n_pert * n_ctrl)),
        "P_Value": p_value,
        "Mean_Diff": float(vals_pert.mean() - vals_ctrl.mean()),
        "Score": float(-np.log(p_value)),
        **roc_metrics,
    }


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
    x = np.asarray(x, dtype=float)
    order = np.argsort(x)
    sorted_x = x[order]
    n = len(x)
    ranks = np.zeros(n, dtype=float)

    i = 0
    while i < n:
        j = i
        while j < n and sorted_x[j] == sorted_x[i]:
            j += 1
        ranks[i:j] = 0.5 * (i + j - 1) + 1
        i = j

    out = np.empty(n, dtype=float)
    out[order] = ranks

    return out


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


def compute_roc_metrics_perturbed_vs_control(
    series_scores: pd.Series,
    perturbed_cells: pd.Index,
    control_cells: pd.Index,
    is_activation: bool,
) -> dict:
    pert_scores = _select_numeric_scores(series_scores, perturbed_cells)
    ctrl_scores = _select_numeric_scores(series_scores, control_cells)

    empty_result = {"ROC_AUC": np.nan}

    if len(pert_scores) == 0 or len(ctrl_scores) == 0:
        return empty_result

    y_true = np.r_[np.ones(len(pert_scores)), np.zeros(len(ctrl_scores))]
    y_score = np.r_[
        pert_scores.to_numpy(dtype=float),
        ctrl_scores.to_numpy(dtype=float),
    ]

    # Direction correction:
    if not is_activation:
        y_score = -y_score

    keep = np.isfinite(y_score)
    y_true = y_true[keep]
    y_score = y_score[keep]

    if np.unique(y_true).size < 2:
        return empty_result

    roc_auc = float(roc_auc_score(y_true, y_score))

    return {"ROC_AUC": roc_auc}
