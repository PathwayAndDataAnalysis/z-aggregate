import argparse
import gc
from pathlib import Path

import decoupler as dc
import scanpy as sc
from aucell_scores import compute_aucell_scores
from benchmark_common import ANALYSIS_DIR
from download_inputs import DATASETS, ensure_datasets
from tqdm.auto import tqdm
from utility_functions import (
    WeightType,
    compute_network_weights,
    preprocess_adata,
    read_adata_file,
    read_prior_network_file,
    score_filename,
)

from src.z_aggregate import run_z_aggregate

MIN_TARGETS = 5
DECOUPLER_BATCH_SIZE = 10_000
PRIOR_NAMES = ("causalpath", "collectri", "dorothea", "ensemble")
Z_AGGREGATE_CONFIGURATIONS = [
    ("causalpath", "UNIFORM"),
    ("collectri", "UNIFORM"),
    ("dorothea", "UNIFORM"),
    ("ensemble", "UNIFORM"),
    ("causalpath", "CORRELATION"),
    ("causalpath", "SPECIFICITY"),
    ("causalpath", "NONZERORATE"),
    ("ensemble", "CORRELATION"),
]


def score_path(dataset, method, prior="causalpath", weight="UNIFORM"):
    return (
        ANALYSIS_DIR
        / "scores"
        / dataset
        / score_filename(dataset, method, prior, weight)
    )


def save_scores(scores, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    scores.sort_index(axis=1).to_parquet(path, engine="pyarrow")
    print(f"Saved {path.name}: {scores.shape[0]:,} cells, {scores.shape[1]} TFs")


def prepare_network(adata, prior_network, weight_type):
    network = prior_network.loc[prior_network["target"].isin(adata.var_names)].copy()
    network = network.loc[
        network.groupby("source")["target"].transform("nunique") >= MIN_TARGETS
    ]
    return compute_network_weights(adata, network, weight_type)


def run_z_aggregate_for_dataset(dataset_path: Path, priors):
    dataset = dataset_path.stem
    pending = []
    for prior, weight in Z_AGGREGATE_CONFIGURATIONS:
        path = score_path(dataset, "z-aggregate", prior, weight)
        if not path.is_file():
            pending.append((prior, weight, path))

    if not pending:
        print(f"Skipping z-aggregate for {dataset}: all outputs exist")
        return

    adata = preprocess_adata(read_adata_file(str(dataset_path)), do_scale=True)
    for prior, weight, path in pending:
        network = prepare_network(adata, priors[prior], WeightType(weight))
        scores, _ = run_z_aggregate(
            adata=adata, priors=network, min_targets=MIN_TARGETS
        )
        save_scores(scores, path)


def run_comparison_methods_for_dataset(dataset_path: Path, priors):
    dataset = dataset_path.stem
    paths = {
        method: score_path(dataset, method) for method in ("viper", "ulm", "zscore")
    }
    pending = {method: path for method, path in paths.items() if not path.is_file()}
    if not pending:
        print(f"Skipping Decoupler for {dataset}: all outputs exist")
        return

    adata = preprocess_adata(read_adata_file(str(dataset_path)), do_scale=False)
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


def run_aucell_for_dataset(dataset_path: Path, priors):
    dataset = dataset_path.stem
    paths = {
        method: score_path(dataset, method)
        for method in ("AUCELL_negative", "AUCELL_positive")
    }
    pending = {method: path for method, path in paths.items() if not path.is_file()}
    if not pending:
        print(f"Skipping AUCell for {dataset}: all outputs exist")
        return

    adata = preprocess_adata(read_adata_file(str(dataset_path)), do_scale=False)
    scores = compute_aucell_scores(adata, priors["causalpath"], min_targets=MIN_TARGETS)
    for method, path in pending.items():
        save_scores(scores[method], path)


def main(argv=None):
    runners = {
        "z-aggregate": run_z_aggregate_for_dataset,
        "decoupler": run_comparison_methods_for_dataset,
        "aucell": run_aucell_for_dataset,
    }
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stages", nargs="+", choices=list(runners), default=list(runners)
    )
    args = parser.parse_args(argv)

    dataset_paths = ensure_datasets(DATASETS, ANALYSIS_DIR / "datasets")
    prior_names = PRIOR_NAMES if "z-aggregate" in args.stages else ("causalpath",)
    priors = {name: read_prior_network_file(name) for name in prior_names}

    for stage in args.stages:
        for path in tqdm(dataset_paths, desc=f"Datasets: {stage}"):
            runners[stage](path, priors)
            gc.collect()


if __name__ == "__main__":
    main()
