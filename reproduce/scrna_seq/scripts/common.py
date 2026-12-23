import hashlib
import inspect
import json
import re
import shutil
import sys
from collections.abc import Mapping
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ANALYSIS_DIR = Path(__file__).resolve().parents[1]
DATASETS_DIR = ANALYSIS_DIR / "datasets"
SCORES_DIR = ANALYSIS_DIR / "scores"
RESULTS_DIR = ANALYSIS_DIR / "results"
COMMON_TF_DIR = ANALYSIS_DIR / "common_tfs"
SCENIC_RESOURCES_DIR = ANALYSIS_DIR / "resources" / "scenic"
CONDITIONS_CACHE_DIR = ANALYSIS_DIR / "cache" / "conditions"
PAIRWISE_DIRS = {
    "methods": RESULTS_DIR / "methods_comparison" / "z_aggregate_vs_rest",
    "weights": RESULTS_DIR / "weights_comparison" / "uniform_vs_rest",
}

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

BUNDLED_PRIOR_DIR = REPOSITORY_ROOT / "priors"
PREPROCESSING_SOURCE = REPOSITORY_ROOT / "src" / "preprocessing.py"


DATASETS = [
    "FrangiehIzar2021_RNA",
    "GasperiniShendure2019_lowMOI",
    "NadigOConner2024_hepg2",
    "NadigOConner2024_jurkat",
    "NormanWeissman2019_filtered",
    "PapalexiSatija2021_eccite_RNA",
    "ReplogleWeissman2022_K562_essential",
    "ReplogleWeissman2022_K562_gwps",
    "ReplogleWeissman2022_rpe1",
    "SunshineHein2023",
    "TianKampmann2021_CRISPRa",
    "TianKampmann2021_CRISPRi",
    "WesselsSatija2023",
]
ACTIVATED_DATASETS = {"TianKampmann2021_CRISPRa", "NormanWeissman2019_filtered"}

MIN_TARGETS = 5
PRIOR_TYPE = "causalpath"
WEIGHT_TYPE = "UNIFORM"
PRIORS = ["causalpath", "collectri", "dorothea", "ensemble"]
WEIGHTS = ["UNIFORM", "CORRELATION", "SPECIFICITY", "DENSITY"]
METHODS = [
    "z-aggregate",
    "viper",
    "ulm",
    "zscore",
    "AUCELL_positive",
    "AUCELL_negative",
]
AUCELL_METHODS = frozenset({"AUCELL_positive", "AUCELL_negative"})

PRIOR_LABELS = {
    "causalpath": "CausalPath",
    "collectri": "CollecTRI",
    "dorothea": "DoRothEA",
    "ensemble": "Ensemble",
}
WEIGHT_LABELS = {
    "UNIFORM": "uniform",
    "CORRELATION": "correlation",
    "SPECIFICITY": "specificity",
    "DENSITY": "density",
}
METHOD_STYLES = {
    "z-aggregate": {"label": "z-aggregate", "color": "#009E73"},
    "viper": {"label": "VIPER", "color": "#D55E00"},
    "ulm": {"label": "ULM", "color": "#0072B2"},
    "zscore": {"label": "zscore", "color": "#CC79A7"},
    "AUCELL_positive": {"label": "AUCell(+)", "color": "#9467BD"},
    "AUCELL_negative": {"label": "AUCell(-)", "color": "#E69F00"},
}

TABLE_METHOD_LABELS = {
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


SCORE_IDENTIFIERS = {
    ("z-aggregate", "SCENIC", "EXISTING"): "SCENIC_modif-1",
    ("z-aggregate", "SCENIC-ALL-MODULES", "EXISTING"): "SCENIC_modif-2",
}


def method_identifier(method: str, prior: str, weight: str) -> str:
    return SCORE_IDENTIFIERS.get((method, prior, weight), f"{method}_{prior}_{weight}")


def score_filename(dataset: str, method: str, prior: str, weight: str) -> str:
    return f"{dataset}_{method_identifier(method, prior, weight)}.parquet"


def score_path(
    dataset: str,
    method: str,
    prior: str = PRIOR_TYPE,
    weight: str = WEIGHT_TYPE,
    scores_dir: Path = SCORES_DIR,
) -> Path:
    return scores_dir / dataset / score_filename(dataset, method, prior, weight)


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


def load_dataset_params(prior_type: str) -> dict[str, dict]:
    path = COMMON_TF_DIR / f"common_tfs_{prior_type}.tsv"
    if not path.is_file():
        raise FileNotFoundError(f"Common-TF table not found: {path}")

    params = {}
    for row in pd.read_csv(path, sep="\t").itertuples(index=False):
        dataset = str(row.dataset).strip()
        tfs = [] if pd.isna(row.common_tfs) else str(row.common_tfs).split(";")
        params[dataset] = {
            "is_activation": dataset in ACTIVATED_DATASETS,
            "common_perturbed_tfs": [tf.strip() for tf in tfs if tf.strip()],
        }
    return params


def select_datasets(available: dict, requested: list[str] | None) -> dict:
    if requested is None:
        return available

    unknown = set(requested) - set(available)
    if unknown:
        raise ValueError(f"Unknown datasets: {sorted(unknown)}")
    return {name: params for name, params in available.items() if name in requested}


def normalize_index(index) -> pd.Index:
    return pd.Index(index.astype(str)).str.strip()


CONTROL_RE = re.compile(
    r"^(?:control|ctrl|negctrl|negative[_ -]?control|non[_ -]?targeting|ntc|nt)$",
    re.IGNORECASE,
)
GUIDE_RE = re.compile(r"^(?:g\d+|\d+)$", re.IGNORECASE)


def get_single_perturbation(label):

    def is_control_token(s: str) -> bool:
        return bool(CONTROL_RE.fullmatch(str(s).strip()))

    if pd.isna(label):
        return None

    label = str(label).strip()
    if not label or label.lower() == "nan":
        return None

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


class PerturbedCellExclusion(Mapping):
    """Per-TF masks of the cells used for correlation and density weights.

    A TF's mask drops every cell whose guide label names the TF, alone or in a
    combination (``EP300_GSE1`` is dropped for EP300 and for GSE1), so that the
    perturbed cells do not shape the weights the TF is evaluated with. TFs
    named in no label have no mask and use all cells. Masks are built on
    access to bound memory.
    """

    def __init__(self, labels: pd.Series):
        codes, uniques = pd.factorize(labels.astype("string"), use_na_sentinel=True)
        self._codes = codes
        self._labels_by_gene: dict[str, list[int]] = {}
        for code, label in enumerate(uniques):
            tokens = re.split(r"[_,+;|/\s]+", str(label).strip())
            for gene in {re.sub(r"g\d+$", "", t, flags=re.IGNORECASE) for t in tokens}:
                if gene:
                    self._labels_by_gene.setdefault(gene, []).append(code)

    def __getitem__(self, tf: str) -> np.ndarray:
        return ~np.isin(self._codes, self._labels_by_gene[tf])

    def __iter__(self):
        return iter(self._labels_by_gene)

    def __len__(self) -> int:
        return len(self._labels_by_gene)


def read_adata_file(path):
    import scanpy as sc

    if not Path(path).is_file():
        raise FileNotFoundError(f"File not found: {path}")
    adata = sc.read_h5ad(path)
    print(f"--- Data loaded successfully. Shape: {adata.shape}")
    return adata


def compute_conditions(dataset: str) -> pd.Series:
    from src.preprocessing import preprocess_adata

    adata = preprocess_adata(
        read_adata_file(DATASETS_DIR / f"{dataset}.h5ad"), do_scale=False
    )
    adata.obs_names = normalize_index(adata.obs_names)
    condition = adata.obs["perturbation"].apply(get_single_perturbation)
    condition = condition.loc[condition.notna()]
    return condition.astype(str).str.strip().rename("condition_clean")


def conditions_cache_key(dataset: str) -> str:
    source = (DATASETS_DIR / f"{dataset}.h5ad").stat()
    code = (
        PREPROCESSING_SOURCE.read_text()
        + "".join(
            inspect.getsource(item)
            for item in (get_single_perturbation, compute_conditions)
        )
        + CONTROL_RE.pattern
        + GUIDE_RE.pattern
    )
    digest = hashlib.sha1(code.encode()).hexdigest()[:12]
    return f"{source.st_size}-{source.st_mtime_ns}-{digest}"


def load_conditions(dataset: str) -> pd.Series:
    path = CONDITIONS_CACHE_DIR / f"{dataset}.{conditions_cache_key(dataset)}.parquet"
    if path.is_file():
        return pd.read_parquet(path)["condition_clean"]

    conditions = compute_conditions(dataset)
    path.parent.mkdir(parents=True, exist_ok=True)
    for stale in path.parent.glob(f"{dataset}.*.parquet"):
        stale.unlink()
    temporary = path.with_suffix(".part")
    conditions.to_frame().to_parquet(temporary, engine="pyarrow")
    temporary.replace(path)
    return conditions


def read_prior_network_file(prior_type: str) -> pd.DataFrame:
    prior_file = (
        BUNDLED_PRIOR_DIR / f"{prior_type}.tsv"
        if prior_type in PRIORS
        else Path(prior_type)
    )
    if not prior_file.is_file():
        raise ValueError(
            f"Unsupported prior_type: {prior_type}. "
            f"Use {', '.join(PRIORS)}, or provide a valid file path."
        )

    sep = "\t" if prior_file.suffix.lower() in [".tsv", ".txt"] else ","
    df = pd.read_csv(prior_file, sep=sep)
    df.columns = (
        df.columns.astype(str)
        .str.lower()
        .str.strip()
        .str.replace(" ", "_", regex=False)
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
    interaction = np.sign(pd.to_numeric(interaction, errors="coerce"))
    df["interaction"] = pd.Series(interaction, index=df.index).replace(0, np.nan)

    df["source"] = df["source"].astype(str).str.strip()
    df["target"] = df["target"].astype(str).str.strip()
    cols_to_keep = ["source", "interaction", "target"]
    if "weight" in df.columns:
        df["weight"] = pd.to_numeric(df["weight"], errors="coerce")
        cols_to_keep.append("weight")

    df = df[cols_to_keep].dropna(subset=["source", "interaction", "target"])
    df = df[
        (df["source"] != "")
        & (df["target"] != "")
        & (df["source"].str.lower() != "nan")
        & (df["target"].str.lower() != "nan")
    ]
    df["interaction"] = df["interaction"].astype(int)
    return df.drop_duplicates().reset_index(drop=True)


ZENODO_RECORD = "https://zenodo.org/api/records/13350497"
CISTARGET_URL = "https://resources.aertslab.org/cistarget"
RANKING_URL = (
    f"{CISTARGET_URL}/databases/homo_sapiens/hg38/refseq_r80/mc_v10_clust/gene_based"
)
SCENIC_RESOURCES = [
    ("allTFs_hg38.txt", f"{CISTARGET_URL}/tf_lists/allTFs_hg38.txt", None),
    (
        "cistarget/motifs-v10nr_clust-nr.hgnc-m0.001-o0.0.tbl",
        f"{CISTARGET_URL}/motif2tf/motifs-v10nr_clust-nr.hgnc-m0.001-o0.0.tbl",
        None,
    ),
    (
        "cistarget/hg38_10kbp_up_10kbp_down_full_tx_v10_clust.genes_vs_motifs.rankings.feather",
        f"{RANKING_URL}/hg38_10kbp_up_10kbp_down_full_tx_v10_clust.genes_vs_motifs.rankings.feather",
        "sha1:60fe44626b5752d31bac611af6e813b1f53fa9be",
    ),
    (
        "cistarget/hg38_500bp_up_100bp_down_full_tx_v10_clust.genes_vs_motifs.rankings.feather",
        f"{RANKING_URL}/hg38_500bp_up_100bp_down_full_tx_v10_clust.genes_vs_motifs.rankings.feather",
        "sha1:d9d4e927b80b2b35344aec0a9fc0a82ae9d76759",
    ),
]


def download_file(url: str, path: Path, checksum: str | None = None) -> Path:
    path = Path(path)
    if path.is_file():
        return path

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".part")
    print(f"Downloading {url}\n  -> {path}", flush=True)
    try:
        with urlopen(url, timeout=120) as source, temporary.open("wb") as target:
            shutil.copyfileobj(source, target)
        if temporary.stat().st_size == 0:
            raise ValueError(f"Empty download: {url}")

        if checksum is not None:
            algorithm, expected = checksum.split(":", 1)
            with temporary.open("rb") as downloaded:
                actual = hashlib.file_digest(downloaded, algorithm).hexdigest()
            if actual != expected:
                raise ValueError(f"Checksum mismatch for {path.name}: {actual}")

        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    return path


def ensure_datasets(names, directory: Path = DATASETS_DIR) -> list[Path]:
    paths = [Path(directory) / f"{name}.h5ad" for name in names]
    missing = [path for path in paths if not path.is_file()]
    if not missing:
        return paths

    with urlopen(ZENODO_RECORD, timeout=120) as response:
        files = {item["key"]: item for item in json.load(response)["files"]}
    unknown = [path.name for path in missing if path.name not in files]
    if unknown:
        raise ValueError(f"Datasets absent from Zenodo record 13350497: {unknown}")

    for path in missing:
        entry = files[path.name]
        download_file(entry["links"]["self"], path, entry["checksum"])
    return paths


def download_scenic_resources(directory: Path = SCENIC_RESOURCES_DIR) -> None:
    for filename, url, checksum in SCENIC_RESOURCES:
        download_file(url, directory / filename, checksum)


def method_label(name: str) -> str:
    return TABLE_METHOD_LABELS.get(name.removesuffix("_UNIFORM"), name)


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


def save_tsv(table: pd.DataFrame, path: Path, *, announce: bool = True) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, sep="\t", index=False)
    if announce:
        print(f"saved: {path}")


def write_table(table: pd.DataFrame, path: Path, *, announce: bool = True) -> None:
    save_tsv(format_method_labels(table), path, announce=announce)
