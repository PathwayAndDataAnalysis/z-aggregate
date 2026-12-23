import json

import decoupler as dc
import numpy as np
import pandas as pd
import scanpy as sc
from common import AUCELL_METHODS, CONTROL_PREFIX, FILES, INTERACTIONS
from ctxcore.genesig import Regulon
from pyscenic.aucell import aucell as scenic_aucell
from scipy.sparse import csr_matrix
from simulated_data_generator import (
    generate_gene_expression,
    generate_ground_truth,
    generate_noisy_prior,
    generate_prior,
)
from src.z_aggregate import run_z_aggregate

PRIOR_TOTAL_MU = 2.0
PRIOR_TOTAL_SIGMA = 1.5
EDGE_EFFECT_STREAM = 1
MIN_TARGETS = 5


def sample_edge_effect_factors(prior_df, log_mu, log_sigma, random_seed):
    if not np.isfinite(log_mu) or not np.isfinite(log_sigma) or log_sigma < 0:
        raise ValueError(
            "tf_effect_log_mu must be finite and tf_effect_log_sigma >= 0."
        )

    rng = np.random.default_rng((random_seed, EDGE_EFFECT_STREAM))
    factors = rng.lognormal(mean=log_mu, sigma=log_sigma, size=len(prior_df))
    return pd.Series(factors, index=prior_df.index, name="Effect_Factor")


def append_control_cells(ground_truth_df, n_control_cells):
    if int(n_control_cells) != n_control_cells or n_control_cells < 2:
        raise ValueError("n_control_cells must be an integer >= 2.")

    controls = pd.DataFrame(
        0,
        index=[f"{CONTROL_PREFIX}{i + 1}" for i in range(int(n_control_cells))],
        columns=ground_truth_df.columns,
        dtype=ground_truth_df.dtypes.iloc[0],
    )
    return pd.concat([ground_truth_df, controls])


def describe_tf_effects(prior_df, edge_factors, tfs):
    counts = pd.crosstab(prior_df["source"], prior_df["interaction"]).reindex(
        index=tfs, columns=[1, -1], fill_value=0
    )
    factors = edge_factors.groupby(prior_df["source"]).agg(["mean", "median"])
    return pd.DataFrame(
        {
            "Mean_Effect_Factor": factors["mean"],
            "Median_Effect_Factor": factors["median"],
            "N_Targets": counts.sum(axis=1),
            "N_Up": counts[1],
            "N_Down": counts[-1],
        },
        index=pd.Index(tfs, name="TF"),
    )


def simulate(params, output_dir):
    seed = params["random_seed"]
    prior_df = generate_prior(
        n_genes=params["n_genes"],
        n_tfs=params["n_tfs"],
        total_mu=PRIOR_TOTAL_MU,
        total_sigma=PRIOR_TOTAL_SIGMA,
        up_probability=params["up_probability"],
        random_seed=seed,
    )
    noisy_prior_df = generate_noisy_prior(
        prior_df=prior_df,
        n_genes=params["n_genes"],
        prior_noise_percentage=params["prior_noise_percentage"],
        random_seed=seed,
    )
    ground_truth_df = generate_ground_truth(
        n_cells=params["n_cells"],
        n_tfs=params["n_tfs"],
        ground_truth_active_inactive_prob=params["ground_truth_active_inactive_prob"],
        random_seed=seed,
    )
    ground_truth_df = append_control_cells(ground_truth_df, params["n_control_cells"])
    edge_factors = sample_edge_effect_factors(
        prior_df,
        log_mu=params["tf_effect_log_mu"],
        log_sigma=params["tf_effect_log_sigma"],
        random_seed=seed,
    )
    expression = generate_gene_expression(
        n_cells=len(ground_truth_df),
        n_genes=params["n_genes"],
        tf_effect_factor=1.0,
        target_libsize=params["target_libsize"],
        random_seed=seed,
        gene_propensity_sigma=params["gene_propensity_sigma"],
        prior_dfs=prior_df.assign(weight=edge_factors),
        ground_truth_dfs=ground_truth_df,
        gamma_shape_parameter=params["gamma_shape_parameter"],
        library_log_sd=params["library_log_sd"],
        mask_probability=params["mask_probability"],
    )
    expression.index = ground_truth_df.index

    output_dir.mkdir(parents=True, exist_ok=True)
    for table, key in ((prior_df, "prior"), (noisy_prior_df, "noisy_prior")):
        table.assign(interaction=table["interaction"].map(INTERACTIONS)).to_csv(
            output_dir / FILES[key], sep="\t", index=False
        )
    ground_truth_df.to_csv(output_dir / FILES["ground_truth"], sep="\t")
    prior_df[["source", "target", "interaction"]].assign(
        interaction=prior_df["interaction"].map(INTERACTIONS),
        Effect_Factor=edge_factors,
    ).to_csv(output_dir / FILES["edge_effects"], sep="\t", index=False)
    describe_tf_effects(prior_df, edge_factors, ground_truth_df.columns).to_csv(
        output_dir / FILES["tf_effects"], sep="\t"
    )
    expression.to_csv(output_dir / FILES["expression"], sep="\t")
    (output_dir / FILES["parameters"]).write_text(json.dumps(params, indent=2))

    print(
        f"Cells: {params['n_cells']} perturbable + {params['n_control_cells']} control"
    )
    print(
        f"Edge effect factors: median {edge_factors.median():.3f}, "
        f"IQR [{edge_factors.quantile(0.25):.3f}, "
        f"{edge_factors.quantile(0.75):.3f}], "
        f"range [{edge_factors.min():.3f}, {edge_factors.max():.3f}]"
    )


def load_inputs(data_dir):
    expression = pd.read_csv(data_dir / FILES["expression"], sep="\t", index_col=0)
    adata = sc.AnnData(
        X=csr_matrix(expression.to_numpy()),
        obs=pd.DataFrame(index=expression.index),
        var=pd.DataFrame(index=expression.columns),
    )
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)

    net = pd.read_csv(data_dir / FILES["noisy_prior"], sep="\t")
    net["interaction"] = net["interaction"].map(
        {label: sign for sign, label in INTERACTIONS.items()}
    )
    return adata, net


def add_aucell(adata, net, seed):
    expression = pd.DataFrame(
        adata.X.toarray(), index=adata.obs_names, columns=adata.var_names
    )
    expressed = expression.gt(0)
    expression = expression.loc[expressed.any(axis=1), expressed.any(axis=0)]
    measured = net.loc[net["target"].isin(adata.var_names)]
    counts = measured.groupby("source")["target"].nunique()
    kept = counts.index[counts >= MIN_TARGETS]
    prior = net.loc[
        net["source"].isin(kept)
        & net["target"].isin(expression.columns)
        & (net["weight"] > 0)
    ]

    for sign, name, suffix in [(1, "positive", "+"), (-1, "negative", "-")]:
        regulons = [
            Regulon(
                name=f"{tf}({suffix})",
                transcription_factor=tf,
                gene2weight=dict(zip(edges["target"], edges["weight"])),
                gene2occurrence={},
                context=frozenset(["activating" if sign == 1 else "repressing"]),
            )
            for tf, edges in prior.loc[prior["interaction"] == sign].groupby("source")
        ]
        if not regulons:
            print(f"Skipping AUCell ({suffix}): no kept TF has {name} targets.")
            continue

        scores = scenic_aucell(
            expression,
            regulons,
            auc_threshold=0.05,
            noweights=False,
            normalize=False,
            seed=seed,
            num_workers=1,
        ).rename(columns={r.name: r.transcription_factor for r in regulons})

        adata.obsm[f"score_aucell_{name}"] = (sign * scores).reindex(adata.obs_names)


def score(data_dir, seed):
    adata, net = load_inputs(data_dir)
    scores, _ = run_z_aggregate(adata, net, min_targets=MIN_TARGETS)
    adata.obsm["score_z-aggregate"] = scores.loc[adata.obs_names].reindex(
        sorted(scores.columns), axis=1
    )

    net_dc = net[["source", "target"]].assign(weight=net["weight"] * net["interaction"])
    dc.mt.ulm(adata, net_dc, tmin=MIN_TARGETS)
    dc.mt.mlm(adata, net_dc, tmin=MIN_TARGETS)
    dc.mt.zscore(adata, net_dc, tmin=MIN_TARGETS)
    add_aucell(adata, net, seed)

    sc.pp.scale(adata)
    dc.mt.viper(adata, net_dc, tmin=MIN_TARGETS)

    return {
        key.removeprefix("score_"): table
        for key, table in adata.obsm.items()
        if key.startswith("score_")
    }


def save_scores(scores, destination):
    destination.mkdir(parents=True, exist_ok=True)
    for method in AUCELL_METHODS - scores.keys():
        (destination / f"{method}.parquet").unlink(missing_ok=True)
    for method, table in scores.items():
        table.to_parquet(destination / f"{method}.parquet")
