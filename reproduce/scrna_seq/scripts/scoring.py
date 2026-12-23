import gc

import numpy as np
import pandas as pd
import scanpy as sc
from common import (
    DATASETS,
    MIN_TARGETS,
    PRIORS,
    PerturbedCellExclusion,
    ensure_datasets,
    read_adata_file,
    read_prior_network_file,
    score_path,
)
from scenic import DATASETS as SCENIC_DATASETS
from tqdm.auto import tqdm

from src.preprocessing import compute_network_weights, preprocess_adata
from src.WeightType import WeightType
from src.z_aggregate import run_z_aggregate

DECOUPLER_BATCH_SIZE = 10_000
Z_AGGREGATE_CONFIGURATIONS = [
    ("causalpath", "UNIFORM"),
    ("collectri", "UNIFORM"),
    ("dorothea", "UNIFORM"),
    ("ensemble", "UNIFORM"),
    ("causalpath", "CORRELATION"),
    ("causalpath", "SPECIFICITY"),
    ("causalpath", "DENSITY"),
    ("ensemble", "CORRELATION"),
]
# Weights derived from expression: computed before gene scaling and without
# each TF's perturbed cells.
DATA_WEIGHTS = {WeightType.CORRELATION, WeightType.DENSITY}
# Ensemble correlation scores are used only by the SCENIC comparison.
CONFIGURATION_DATASETS = {("ensemble", "CORRELATION"): set(SCENIC_DATASETS)}


def save_scores(scores: pd.DataFrame, path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    scores.sort_index(axis=1).to_parquet(path, engine="pyarrow")
    print(f"Saved {path.name}: {scores.shape[0]:,} cells, {scores.shape[1]} TFs")


def prepare_network(adata, prior_network: pd.DataFrame, weight_type: WeightType):
    network = prior_network.loc[prior_network["target"].isin(adata.var_names)].copy()
    network = network.loc[
        network.groupby("source")["target"].transform("nunique") >= MIN_TARGETS
    ]
    cells = (
        PerturbedCellExclusion(adata.obs["perturbation"])
        if weight_type in DATA_WEIGHTS
        else None
    )
    return compute_network_weights(adata, network, weight_type, cell_masks=cells)


def score_z_aggregate(dataset_path, priors) -> None:
    dataset = dataset_path.stem
    pending = [
        (prior, weight, path)
        for prior, weight in Z_AGGREGATE_CONFIGURATIONS
        if dataset in CONFIGURATION_DATASETS.get((prior, weight), {dataset})
        and not (path := score_path(dataset, "z-aggregate", prior, weight)).is_file()
    ]
    if not pending:
        print(f"Skipping z-aggregate for {dataset}: all outputs exist")
        return

    adata = preprocess_adata(read_adata_file(dataset_path), do_scale=False)
    # Data-derived weights use the unscaled expression: density counts
    # detected cells (after centering, > 0 would mean above the gene's mean),
    # and Spearman weights, unchanged by scaling, avoid scanning the dense
    # scaled matrix.
    unscaled_networks = {
        (prior, weight): prepare_network(adata, priors[prior], WeightType(weight))
        for prior, weight, _ in pending
        if weight in DATA_WEIGHTS
    }
    sc.pp.scale(adata)
    for prior, weight, path in pending:
        network = unscaled_networks.get((prior, weight))
        if network is None:
            network = prepare_network(adata, priors[prior], WeightType(weight))
        scores, _ = run_z_aggregate(
            adata=adata, priors=network, min_targets=MIN_TARGETS
        )
        save_scores(scores, path)


def score_decoupler(dataset_path, priors) -> None:
    import decoupler as dc
    import scanpy as sc

    dataset = dataset_path.stem
    paths = {
        method: score_path(dataset, method) for method in ("viper", "ulm", "zscore")
    }
    pending = {method: path for method, path in paths.items() if not path.is_file()}
    if not pending:
        print(f"Skipping Decoupler for {dataset}: all outputs exist")
        return

    adata = preprocess_adata(read_adata_file(dataset_path), do_scale=False)
    network = prepare_network(adata, priors["causalpath"], WeightType.UNIFORM)
    network["weight"] = network["interaction"] * network["weight"]
    network = network[["source", "target", "weight"]]

    unscaled_methods = [method for method in pending if method != "viper"]
    if unscaled_methods:
        dc.mt.decouple(
            adata,
            network,
            methods=unscaled_methods,
            tmin=MIN_TARGETS,
            bsize=DECOUPLER_BATCH_SIZE,
            verbose=True,
        )

    if "viper" in pending:
        sc.pp.scale(adata)
        dc.mt.decouple(
            adata,
            network,
            methods=["viper"],
            tmin=MIN_TARGETS,
            bsize=DECOUPLER_BATCH_SIZE,
            verbose=True,
        )

    for method, path in pending.items():
        save_scores(adata.obsm[f"score_{method}"].astype(float), path)


def compute_aucell_scores(adata, network, *, min_targets=5, seed=42, batch_size=1000):
    from ctxcore.genesig import GeneSignature
    from pyscenic.aucell import aucell

    if batch_size < 1 or min_targets < 1:
        raise ValueError("batch_size and min_targets must be positive")
    if not adata.obs_names.is_unique or not adata.var_names.is_unique:
        raise ValueError("AUCell requires unique cell and gene identifiers")

    prior = network.loc[network["target"].isin(adata.var_names)]
    prior = prior.loc[
        prior.groupby("source")["target"].transform("nunique") >= min_targets
    ]
    signatures = []
    sets_by_method = {}

    for sign, method in [(1, "AUCELL_positive"), (-1, "AUCELL_negative")]:
        names = {}
        edges = prior.loc[prior["interaction"] == sign]
        for tf, group in edges.groupby("source", sort=True):
            targets = dict.fromkeys(group["target"], 1.0)
            name = f"{method}:{tf}"
            names[name] = tf
            signatures.append(GeneSignature(name=name, gene2weight=targets))
        sets_by_method[method] = (sign, names)

    batches = []
    if signatures:
        for start in tqdm(
            range(0, adata.n_obs, batch_size), desc="AUCell cell batches"
        ):
            expression = adata[start : start + batch_size].to_df()
            values = expression.to_numpy()
            if not np.isfinite(values).all() or (values < 0).any():
                raise ValueError("AUCell expression must be finite and nonnegative")

            scores = aucell(
                expression,
                signatures,
                auc_threshold=0.05,
                noweights=True,
                normalize=False,
                seed=seed,
                num_workers=1,
            )
            if not np.isfinite(scores.to_numpy()).all():
                raise ValueError("AUCell produced nonfinite scores")
            batches.append(scores.reindex(expression.index))

    combined = (
        pd.concat(batches).reindex(adata.obs_names)
        if batches
        else pd.DataFrame(index=adata.obs_names)
    )
    output = {}
    for method, (sign, names) in sets_by_method.items():
        scores = sign * combined.reindex(columns=list(names))
        scores = scores.rename(columns=names).sort_index(axis=1)
        scores.index.name = "Cell"
        output[method] = scores
    return output


def score_aucell(dataset_path, priors) -> None:
    dataset = dataset_path.stem
    paths = {
        method: score_path(dataset, method)
        for method in ("AUCELL_negative", "AUCELL_positive")
    }
    pending = {method: path for method, path in paths.items() if not path.is_file()}
    if not pending:
        print(f"Skipping AUCell for {dataset}: all outputs exist")
        return

    adata = preprocess_adata(read_adata_file(dataset_path), do_scale=False)
    scores = compute_aucell_scores(adata, priors["causalpath"], min_targets=MIN_TARGETS)
    for method, path in pending.items():
        save_scores(scores[method], path)


STAGES = {
    "z-aggregate": score_z_aggregate,
    "decoupler": score_decoupler,
    "aucell": score_aucell,
}


def score_datasets(
    datasets: list[str] | None = None, stages: list[str] | None = None
) -> None:
    stages = list(STAGES) if stages is None else stages
    dataset_paths = ensure_datasets(DATASETS if datasets is None else datasets)
    prior_names = PRIORS if "z-aggregate" in stages else ["causalpath"]
    priors = {name: read_prior_network_file(name) for name in prior_names}

    for stage in stages:
        for path in tqdm(dataset_paths, desc=f"Datasets: {stage}"):
            STAGES[stage](path, priors)
            gc.collect()
