import argparse
import gc
import os
import pickle
import sys
from functools import partial
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np  # noqa: E402

# pySCENIC 0.12.1 still references this alias removed by newer NumPy releases.
if "object" not in vars(np):
    np.object = object

import pandas as pd  # noqa: E402
import scenic_common as scenic  # noqa: E402
from arboreto.algo import _prepare_input  # noqa: E402
from arboreto.core import (  # noqa: E402
    EARLY_STOP_WINDOW_LENGTH,
    SGBM_KWARGS,
    infer_partial_network,
    to_tf_matrix,
)
from arboreto.utils import load_tf_names  # noqa: E402
from ctxcore.rnkdb import FeatherRankingDatabase  # noqa: E402
from download_inputs import download_scenic_resources, ensure_datasets  # noqa: E402
from pyscenic.aucell import aucell  # noqa: E402
from pyscenic.transform import (  # noqa: E402
    df2regulons,
    module2features_auc1st_impl,
    modules2df,
)
from pyscenic.utils import load_motif_annotations, modules_from_adjacencies  # noqa: E402
from scipy.sparse import issparse  # noqa: E402
from tqdm.auto import tqdm  # noqa: E402
from utility_functions import (  # noqa: E402
    WeightType,
    compute_network_weights,
    preprocess_adata,
    read_adata_file,
    read_prior_network_file,
)

from src.z_aggregate import run_z_aggregate  # noqa: E402

SEED = 42


def infer_grn(ex_matrix, tf_names):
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


def prune_modules(modules, db_files, motif_file):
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
    """Remove self-targets and require at least five remaining targets."""
    filtered = []
    for regulon in regulons:
        tf = regulon.transcription_factor
        targets = {
            gene: weight for gene, weight in regulon.gene2weight.items() if gene != tf
        }
        if len(targets) < scenic.MIN_TARGETS:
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


def run_scenic(dataset_path):
    dataset_path = Path(dataset_path)
    ensure_datasets([dataset_path.stem], dataset_path.parent)
    download_scenic_resources(scenic.RESOURCES_DIR)
    resources = scenic.RESOURCES_DIR / "cistarget"
    tf_file = scenic.RESOURCES_DIR / "allTFs_hg38.txt"
    motif_file = resources / "motifs-v10nr_clust-nr.hgnc-m0.001-o0.0.tbl"
    databases = [
        resources
        / "hg38_10kbp_up_10kbp_down_full_tx_v10_clust.genes_vs_motifs.rankings.feather",
        resources
        / "hg38_500bp_up_100bp_down_full_tx_v10_clust.genes_vs_motifs.rankings.feather",
    ]
    output_dir = scenic.INFERENCE_DIR / dataset_path.stem
    output_dir.mkdir(parents=True, exist_ok=True)

    print("[1/6] Load and preprocess expression", flush=True)
    adata = preprocess_adata(read_adata_file(str(dataset_path)), do_scale=False)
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
    path = scenic.score_path(scenic.SCORES_DIR, dataset_path.stem, scenic.SCENIC_METHOD)
    path.parent.mkdir(parents=True, exist_ok=True)
    scores.to_parquet(path)
    print(f"Saved {path}: {scores.shape[0]:,} cells, {scores.shape[1]} regulons")


def generate_comparison_scores(
    dataset_path, prior_path, scores_dir, *, prior_updated=False
):
    dataset = dataset_path.stem
    pending = {}
    for method in scenic.COMPARISONS:
        path = scenic.score_path(scores_dir, dataset, method)
        refresh = prior_updated and method in ("SCENIC_modif-1", "SCENIC_modif-2")
        if refresh or not path.is_file():
            pending[method] = path
    if not pending:
        return

    adata = preprocess_adata(read_adata_file(str(dataset_path)), do_scale=True)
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
            prior.groupby("source")["target"].transform("nunique") >= scenic.MIN_TARGETS
        ]
        if prior.empty:
            scores = pd.DataFrame(index=adata.obs_names)
        else:
            network = compute_network_weights(adata, prior, weight_type)
            scores, _ = run_z_aggregate(
                adata=adata, priors=network, min_targets=scenic.MIN_TARGETS
            )
        path.parent.mkdir(parents=True, exist_ok=True)
        scores.sort_index(axis=1).to_parquet(path)
        print(f"Saved {path.name}: {scores.shape[0]:,} cells, {scores.shape[1]} TFs")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path)
    args = parser.parse_args(argv)
    dataset_paths = (
        [args.dataset]
        if args.dataset is not None
        else [
            scenic.ANALYSIS_DIR / "datasets" / f"{dataset}.h5ad"
            for dataset in scenic.DATASETS
        ]
    )

    for dataset_path in dataset_paths:
        ensure_datasets([dataset_path.stem], dataset_path.parent)
        dataset = dataset_path.stem
        prior_path = scenic.INFERENCE_DIR / dataset / "scenic_prior.tsv"
        default_path = scenic.score_path(
            scenic.SCORES_DIR, dataset, scenic.SCENIC_METHOD
        )
        prior_updated = (
            args.dataset is not None
            or not prior_path.is_file()
            or not default_path.is_file()
        )
        if prior_updated:
            run_scenic(dataset_path)
        generate_comparison_scores(
            dataset_path, prior_path, scenic.SCORES_DIR, prior_updated=prior_updated
        )
        gc.collect()


if __name__ == "__main__":
    main()
