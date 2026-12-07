import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from anndata.io import read_elem
from pyarrow.parquet import read_schema

ANALYSIS_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ANALYSIS_DIR.parents[1]))
sys.path.insert(0, str(ANALYSIS_DIR / "scripts"))

from utility_functions import (  # noqa: E402
    get_single_perturbation,
    normalize_index,
    save_tsv,
)

SCORES_DIR = ANALYSIS_DIR / "scores"
RESULTS_DIR = ANALYSIS_DIR / "results" / "scenic"
INFERENCE_DIR = RESULTS_DIR / "inference"
RESOURCES_DIR = ANALYSIS_DIR / "resources" / "scenic"
MIN_TARGETS = 5

DATASETS = {
    "PapalexiSatija2021_eccite_RNA": {"is_activation": False},
    "TianKampmann2021_CRISPRa": {"is_activation": True},
    "GasperiniShendure2019_lowMOI": {"is_activation": False},
    "TianKampmann2021_CRISPRi": {"is_activation": False},
    "WesselsSatija2023": {"is_activation": False},
}

SCENIC_METHOD = "SCENIC_default"
SCENIC_LABEL = "SCENIC: default"

COMPARISONS = {
    "SCENIC_modif-1": {
        "label": "SCENIC: modif-1",
        "color": "#C9E380",
    },
    "SCENIC_modif-2": {
        "label": "SCENIC: modif-2",
        "color": "#427F05",
    },
    "z-aggregate_ensemble_UNIFORM": {
        "label": "z-aggregate: uniform",
        "color": "#009E73",
    },
    "z-aggregate_ensemble_CORRELATION": {
        "label": "z-aggregate: correlation",
        "color": "#0072B2",
    },
}

MIN_POS_CELLS = 2
MIN_NEG_CELLS = 2
METHOD_LABELS = {
    SCENIC_METHOD: SCENIC_LABEL,
    **{name: settings["label"] for name, settings in COMPARISONS.items()},
}
METHOD_COLUMNS = ("Method", "Top_Method", "Second_Method")


def comparison_methods(comparison):
    return {
        SCENIC_METHOD: {"label": SCENIC_LABEL, "color": "#9467BD"},
        comparison: COMPARISONS[comparison].copy(),
    }


def format_method_labels(table):
    result = table.copy()
    for column in METHOD_COLUMNS:
        if column in result:
            result[column] = result[column].replace(METHOD_LABELS)

    return result


def write_table(table, path):
    save_tsv(format_method_labels(table), path)


def score_path(scores_dir, dataset, method):
    return scores_dir / dataset / f"{dataset}_{method}.parquet"


def load_condition_labels(path):
    with h5py.File(path, "r") as handle:
        obs = handle["obs"]
        cells = normalize_index(read_elem(obs[obs.attrs["_index"]]))
        conditions = pd.Series(read_elem(obs["perturbation"]), index=cells)
    if not conditions.index.is_unique:
        raise ValueError(f"Duplicate normalized cell identifiers: {path}")
    conditions = conditions.map(get_single_perturbation).dropna()

    return conditions.astype(str).str.strip().rename("condition_clean")


def read_tf_scores(path, perturbed_tfs, suffix=""):
    columns = [
        name
        for name in read_schema(path).names
        if name.strip().endswith(suffix)
        and (name.strip().removesuffix(suffix).strip() in perturbed_tfs)
    ]
    scores = pd.read_parquet(path, columns=columns)
    scores.index = normalize_index(scores.index)
    scores.columns = (
        normalize_index(scores.columns).str.removesuffix(suffix).str.strip()
    )
    if not scores.index.is_unique or not scores.columns.is_unique:
        raise ValueError(f"Duplicate normalized cell or TF identifiers: {path}")
    return scores.apply(pd.to_numeric, errors="coerce")


def load_dataset(dataset, comparison):
    z_path = score_path(SCORES_DIR, dataset, comparison)
    conditions = load_condition_labels(ANALYSIS_DIR / "datasets" / f"{dataset}.h5ad")
    perturbed_tfs = set(conditions.unique()) - {"control"}

    aucell = read_tf_scores(
        score_path(SCORES_DIR, dataset, SCENIC_METHOD), perturbed_tfs, "(+)"
    )
    z_scores = read_tf_scores(z_path, perturbed_tfs)
    scores = {
        SCENIC_METHOD: aucell,
        comparison: z_scores,
    }

    shared = conditions.index.intersection(aucell.index, sort=False).intersection(
        z_scores.index, sort=False
    )
    conditions = conditions.loc[shared]
    scores = {method: table.loc[shared] for method, table in scores.items()}
    tfs = sorted(
        perturbed_tfs
        & set.intersection(*(set(table.columns) for table in scores.values()))
    )

    scores = {method: table.loc[:, tfs] for method, table in scores.items()}
    finite = np.logical_and.reduce(
        [np.isfinite(table.to_numpy(dtype=float)) for table in scores.values()]
    )
    scores = {method: table.where(finite) for method, table in scores.items()}

    print(f"  {dataset}: {len(shared):,} matched cells; {len(tfs)} matched TFs")
    return conditions, scores, tfs


def iter_tf_comparisons(conditions, scores, tfs):
    for tf in tfs:
        cells = conditions.index[(conditions == tf) | (conditions == "control")]
        matrix = pd.DataFrame(
            {method: table.loc[cells, tf] for method, table in scores.items()}
        )
        matrix = matrix.loc[np.isfinite(matrix.to_numpy(dtype=float)).all(axis=1)]

        labels = conditions.loc[matrix.index]
        if (labels == tf).sum() >= MIN_POS_CELLS and (
            labels == "control"
        ).sum() >= MIN_NEG_CELLS:
            yield tf, labels, matrix


def result_directory(comparison, stage):
    root = RESULTS_DIR / f"{SCENIC_METHOD}_vs_{comparison}"
    return root / stage
