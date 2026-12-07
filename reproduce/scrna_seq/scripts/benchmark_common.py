from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from utility_functions import normalize_index

ANALYSIS_DIR = Path(__file__).resolve().parents[1]
PRIOR_TYPE = "causalpath"
WEIGHT_TYPE = "UNIFORM"
BASE_METHODS = ["z-aggregate", "viper", "ulm", "zscore"]
METHODS = BASE_METHODS + ["AUCELL_positive", "AUCELL_negative"]
AUCELL_METHODS = frozenset({"AUCELL_positive", "AUCELL_negative"})

METHOD_LABELS = {
    "AUCELL_positive": "AUCell(+)",
    "AUCELL_negative": "AUCell(-)",
}
METHOD_COLUMNS = frozenset(
    {
        "Method",
        "Method_Label",
        "Top_Method",
        "Second_Method",
        "Skipped_Method",
        "Untested_Methods",
        "Plotted_Methods",
        "Omitted_Methods",
        "DeLong_Unavailable_Methods",
    }
)


def method_label(name: str) -> str:
    return METHOD_LABELS.get(name.removesuffix("_UNIFORM"), name)


def format_method_labels(table: pd.DataFrame) -> pd.DataFrame:
    result = table.copy()
    for column in METHOD_COLUMNS.intersection(result.columns):
        result[column] = result[column].map(
            lambda value: (
                ";".join(method_label(name) for name in value.split(";"))
                if isinstance(value, str)
                else value
            )
        )

    return result


def write_table(table: pd.DataFrame, path: Path, *, announce: bool = True) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    format_method_labels(table).to_csv(path, sep="\t", index=False)
    if announce:
        print(f"saved: {path}")


def select_datasets(available: dict, requested: list[str] | None) -> dict:
    if requested is None:
        return available

    unknown = set(requested) - set(available)
    if unknown:
        raise ValueError(f"Unknown datasets: {sorted(unknown)}")

    return {name: params for name, params in available.items() if name in requested}


def read_score_table(path: Path, tf_list: list[str]) -> pd.DataFrame:
    available = pd.Index(pq.read_schema(path).names)
    columns = available[available.astype(str).str.strip().isin(tf_list)].tolist()
    scores = pd.read_parquet(path, columns=columns)
    scores.index = normalize_index(scores.index)
    scores.columns = normalize_index(scores.columns)
    if not scores.index.is_unique or not scores.columns.is_unique:
        raise ValueError(f"Duplicate normalized cell or TF identifiers: {path}")

    scores = scores.apply(pd.to_numeric, errors="coerce")
    values = scores.to_numpy(dtype=float)
    finite = values[np.isfinite(values)]

    if "_AUCELL_negative_" in path.name and (finite > 0).any():
        raise ValueError(f"Expected non-positive AUCELL_negative scores: {path}")
    if "_AUCELL_positive_" in path.name and (finite < 0).any():
        raise ValueError(f"Expected nonnegative AUCELL_positive scores: {path}")

    return scores.reindex(columns=tf_list, fill_value=np.nan)
