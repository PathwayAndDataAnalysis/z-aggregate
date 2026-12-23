import gc
import pickle
from functools import partial
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from anndata.io import read_elem
from common import (
    DATASETS_DIR,
    MIN_TARGETS,
    RESULTS_DIR,
    SCENIC_RESOURCES_DIR,
    SCORES_DIR,
    PerturbedCellExclusion,
    download_scenic_resources,
    ensure_datasets,
    get_single_perturbation,
    normalize_index,
    read_adata_file,
    read_prior_network_file,
    save_tsv,
)
from pyarrow.parquet import read_schema
from tqdm.auto import tqdm

SCENIC_RESULTS_DIR = RESULTS_DIR / "scenic"
INFERENCE_DIR = SCENIC_RESULTS_DIR / "inference"
SEED = 42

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
    "SCENIC_modif-1": {"label": "SCENIC: modif-1", "color": "#C9E380"},
    "SCENIC_modif-2": {"label": "SCENIC: modif-2", "color": "#427F05"},
    "z-aggregate_ensemble_UNIFORM": {
        "label": "z-aggregate: uniform",
        "color": "#009E73",
    },
    "z-aggregate_ensemble_CORRELATION": {
        "label": "z-aggregate: correlation",
        "color": "#0072B2",
    },
}
METHOD_LABELS = {
    SCENIC_METHOD: SCENIC_LABEL,
    **{name: settings["label"] for name, settings in COMPARISONS.items()},
}
METHOD_COLUMNS = ("Method", "Top_Method", "Second_Method")
MIN_POS_CELLS = 2
MIN_NEG_CELLS = 2


def selected_datasets(requested: list[str] | None) -> list[str]:
    if requested is None:
        return list(DATASETS)
    unknown = set(requested) - set(DATASETS)
    if unknown:
        raise ValueError(f"Unknown SCENIC datasets: {sorted(unknown)}")
    return [name for name in DATASETS if name in requested]


def comparison_methods(comparison: str) -> dict[str, dict[str, str]]:
    return {
        SCENIC_METHOD: {"label": SCENIC_LABEL, "color": "#9467BD"},
        comparison: COMPARISONS[comparison].copy(),
    }


def result_directory(comparison: str, stage: str) -> Path:
    return SCENIC_RESULTS_DIR / f"{SCENIC_METHOD}_vs_{comparison}" / stage


def write_table(table: pd.DataFrame, path: Path) -> None:
    result = table.copy()
    for column in METHOD_COLUMNS:
        if column in result:
            result[column] = result[column].replace(METHOD_LABELS)
    save_tsv(result, path)


def score_path(dataset: str, method: str) -> Path:
    return SCORES_DIR / dataset / f"{dataset}_{method}.parquet"


def load_condition_labels(path: Path) -> pd.Series:
    with h5py.File(path, "r") as handle:
        obs = handle["obs"]
        cells = normalize_index(read_elem(obs[obs.attrs["_index"]]))
        conditions = pd.Series(read_elem(obs["perturbation"]), index=cells)
    if not conditions.index.is_unique:
        raise ValueError(f"Duplicate normalized cell identifiers: {path}")
    conditions = conditions.map(get_single_perturbation).dropna()
    return conditions.astype(str).str.strip().rename("condition_clean")


def read_tf_scores(
    path: Path, perturbed_tfs: set[str], suffix: str = ""
) -> pd.DataFrame:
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


def load_dataset(dataset: str, comparison: str):
    conditions = load_condition_labels(DATASETS_DIR / f"{dataset}.h5ad")
    perturbed_tfs = set(conditions.unique()) - {"control"}

    aucell = read_tf_scores(score_path(dataset, SCENIC_METHOD), perturbed_tfs, "(+)")
    z_scores = read_tf_scores(score_path(dataset, comparison), perturbed_tfs)
    scores = {SCENIC_METHOD: aucell, comparison: z_scores}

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


def iter_tf_comparisons(conditions: pd.Series, scores: dict, tfs: list[str]):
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


def patch_numpy_for_pyscenic() -> None:
    if "object" not in vars(np):
        np.object = object


def infer_grn(ex_matrix: pd.DataFrame, tf_names: list[str]) -> pd.DataFrame:
    from arboreto.algo import _prepare_input
    from arboreto.core import (
        EARLY_STOP_WINDOW_LENGTH,
        SGBM_KWARGS,
        infer_partial_network,
        to_tf_matrix,
    )

    matrix, genes, tf_names = _prepare_input(ex_matrix, ex_matrix.columns, tf_names)
    tf_matrix, tf_genes = to_tf_matrix(matrix, genes, tf_names)
    infer_target = partial(
        infer_partial_network,
        regressor_type="GBM",
        regressor_kwargs=SGBM_KWARGS,
        tf_matrix=tf_matrix,
        tf_matrix_gene_names=tf_genes,
        include_meta=False,
        early_stop_window_length=EARLY_STOP_WINDOW_LENGTH,
        seed=SEED,
    )
    edges = []
    for i, gene in enumerate(tqdm(genes, desc="GRNBoost2")):
        edges.append(
            infer_target(target_gene_name=gene, target_gene_expression=matrix[:, i])
        )
    return pd.concat(edges, ignore_index=True).sort_values(
        "importance", ascending=False
    )


def prune_modules(modules, db_files: list[Path], motif_file: Path) -> pd.DataFrame:
    from ctxcore.rnkdb import FeatherRankingDatabase
    from pyscenic.transform import module2features_auc1st_impl, modules2df
    from pyscenic.utils import load_motif_annotations

    annotations = load_motif_annotations(
        str(motif_file), motif_similarity_fdr=0.001, orthologous_identity_threshold=0.0
    )
    feature_func = partial(
        module2features_auc1st_impl,
        rank_threshold=1500,
        auc_threshold=0.05,
        nes_threshold=3.0,
        filter_for_annotation=True,
    )
    frames = []
    for path in tqdm(db_files, desc="cisTarget"):
        database = FeatherRankingDatabase(str(path), path.stem)
        frames.append(
            modules2df(
                database,
                modules,
                annotations,
                weighted_recovery=False,
                module2features_func=feature_func,
            )
        )
    return pd.concat(frames)


def filter_regulons(regulons):
    filtered = []
    for regulon in regulons:
        tf = regulon.transcription_factor
        targets = {
            gene: weight for gene, weight in regulon.gene2weight.items() if gene != tf
        }
        if len(targets) < MIN_TARGETS:
            continue
        if tf in regulon.gene2weight:
            regulon = regulon.copy(
                gene2weight=targets,
                gene2occurrence={
                    gene: count
                    for gene, count in regulon.gene2occurrence.items()
                    if gene != tf
                },
            )
        filtered.append(regulon)
    if not filtered:
        raise ValueError("No regulons have at least five non-self targets.")
    return filtered


def run_scenic(dataset_path: Path) -> None:
    patch_numpy_for_pyscenic()
    from arboreto.utils import load_tf_names
    from pyscenic.aucell import aucell
    from pyscenic.transform import df2regulons
    from pyscenic.utils import modules_from_adjacencies
    from scipy.sparse import issparse

    from src.preprocessing import preprocess_adata

    dataset_path = Path(dataset_path)
    ensure_datasets([dataset_path.stem], dataset_path.parent)
    download_scenic_resources()
    resources = SCENIC_RESOURCES_DIR / "cistarget"
    tf_file = SCENIC_RESOURCES_DIR / "allTFs_hg38.txt"
    motif_file = resources / "motifs-v10nr_clust-nr.hgnc-m0.001-o0.0.tbl"
    databases = [
        resources
        / "hg38_10kbp_up_10kbp_down_full_tx_v10_clust.genes_vs_motifs.rankings.feather",
        resources
        / "hg38_500bp_up_100bp_down_full_tx_v10_clust.genes_vs_motifs.rankings.feather",
    ]
    output_dir = INFERENCE_DIR / dataset_path.stem
    output_dir.mkdir(parents=True, exist_ok=True)

    print("[1/6] Load and preprocess expression", flush=True)
    adata = preprocess_adata(read_adata_file(dataset_path), do_scale=False)
    if not adata.obs_names.is_unique or not adata.var_names.is_unique:
        raise ValueError("Cell and gene identifiers must be unique.")
    values = adata.X.data if issparse(adata.X) else adata.X
    if not np.isfinite(values).all() or np.min(values, initial=0) < 0:
        raise ValueError("Expression must be finite and nonnegative.")
    expression = adata.to_df()
    del adata, values

    tf_names = [tf for tf in load_tf_names(str(tf_file)) if tf in expression.columns]
    if not tf_names:
        raise ValueError("The TF list does not match the gene identifiers.")

    print("[2/6] Infer candidate edges with GRNBoost2", flush=True)
    adjacencies = infer_grn(expression, tf_names)[["TF", "target", "importance"]]
    adjacencies.to_csv(output_dir / "adjacencies.tsv", sep="\t", index=False)

    print("[3/6] Build activating and repressing modules", flush=True)
    modules = modules_from_adjacencies(
        adjacencies,
        expression,
        keep_only_activating=False,
        thresholds=(0.75, 0.90),
        top_n_targets=(50,),
        top_n_regulators=(5, 10, 50),
        min_genes=20,
        absolute_thresholds=False,
        rho_dichotomize=True,
        rho_threshold=0.03,
        rho_mask_dropouts=False,
    )
    if not modules:
        raise ValueError("No modules were formed from the inferred network.")

    print("[4/6] Enrich and prune modules with cisTarget", flush=True)
    motifs = prune_modules(modules, databases, motif_file)
    if motifs.empty:
        raise ValueError("No enriched motifs; check resource overlap and expression.")
    motifs = motifs.loc[motifs[("Enrichment", "TargetGenes")].map(len) > 0]
    if motifs.empty:
        raise ValueError("Enriched motifs have no target genes.")

    print("[5/6] Construct regulons and the signed prior", flush=True)
    regulons = df2regulons(motifs)
    prior = pd.DataFrame(
        [
            (
                regulon.transcription_factor,
                -1 if "repressing" in regulon.context else 1,
                target,
                weight,
            )
            for regulon in regulons
            for target, weight in regulon.gene2weight.items()
        ],
        columns=["source", "interaction", "target", "weight"],
    )
    prior = prior.loc[prior["source"] != prior["target"]]

    print("[6/6] Filter regulons and calculate AUCell scores", flush=True)
    scores = aucell(
        expression,
        filter_regulons(regulons),
        auc_threshold=0.05,
        noweights=False,
        normalize=False,
        seed=SEED,
        num_workers=1,
    )
    if not scores.index.is_unique or set(scores.index) != set(expression.index):
        raise ValueError("AUCell cell identifiers do not match expression.")
    scores = scores.reindex(expression.index)
    if not np.isfinite(scores.to_numpy()).all():
        raise ValueError("AUCell produced nonfinite scores.")

    with (output_dir / "regulons.pkl").open("wb") as stream:
        pickle.dump(regulons, stream)
    prior.to_csv(output_dir / "scenic_prior.tsv", sep="\t", index=False)
    scores.index.name = "Cell"
    path = score_path(dataset_path.stem, SCENIC_METHOD)
    path.parent.mkdir(parents=True, exist_ok=True)
    scores.to_parquet(path)
    print(f"Saved {path}: {scores.shape[0]:,} cells, {scores.shape[1]} regulons")


def generate_comparison_scores(
    dataset_path: Path, prior_path: Path, *, prior_updated: bool = False
) -> None:
    from src.preprocessing import compute_network_weights, preprocess_adata
    from src.WeightType import WeightType
    from src.z_aggregate import run_z_aggregate

    dataset = dataset_path.stem
    pending = {}
    for method in COMPARISONS:
        path = score_path(dataset, method)
        refresh = prior_updated and method in ("SCENIC_modif-1", "SCENIC_modif-2")
        if refresh or not path.is_file():
            pending[method] = path
    if not pending:
        return

    adata = preprocess_adata(read_adata_file(dataset_path), do_scale=True)
    scenic_prior = read_prior_network_file(str(prior_path))
    ensemble_prior = read_prior_network_file("ensemble")
    configurations = {
        "SCENIC_modif-1": (
            scenic_prior.loc[scenic_prior["interaction"] > 0],
            WeightType.EXISTING,
        ),
        "SCENIC_modif-2": (scenic_prior, WeightType.EXISTING),
        "z-aggregate_ensemble_UNIFORM": (ensemble_prior, WeightType.UNIFORM),
        "z-aggregate_ensemble_CORRELATION": (ensemble_prior, WeightType.CORRELATION),
    }
    for method, path in pending.items():
        prior, weight_type = configurations[method]
        prior = prior.loc[prior["target"].isin(adata.var_names)].copy()
        prior = prior.loc[
            prior.groupby("source")["target"].transform("nunique") >= MIN_TARGETS
        ]
        if prior.empty:
            scores = pd.DataFrame(index=adata.obs_names)
        else:
            cells = (
                PerturbedCellExclusion(adata.obs["perturbation"])
                if weight_type == WeightType.CORRELATION
                else None
            )
            network = compute_network_weights(
                adata, prior, weight_type, cell_masks=cells
            )
            scores, _ = run_z_aggregate(
                adata=adata, priors=network, min_targets=MIN_TARGETS
            )
        path.parent.mkdir(parents=True, exist_ok=True)
        scores.sort_index(axis=1).to_parquet(path)
        print(f"Saved {path.name}: {scores.shape[0]:,} cells, {scores.shape[1]} TFs")


def run_inference(datasets: list[str] | None = None, *, rerun: bool = False) -> None:
    for dataset in selected_datasets(datasets):
        dataset_path = DATASETS_DIR / f"{dataset}.h5ad"
        ensure_datasets([dataset])
        prior_path = INFERENCE_DIR / dataset / "scenic_prior.tsv"
        prior_updated = (
            rerun
            or not prior_path.is_file()
            or not score_path(dataset, SCENIC_METHOD).is_file()
        )
        if prior_updated:
            run_scenic(dataset_path)
        generate_comparison_scores(
            dataset_path, prior_path, prior_updated=prior_updated
        )
        gc.collect()
