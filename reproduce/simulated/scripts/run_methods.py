import sys
from pathlib import Path

import decoupler as dc
import pandas as pd
import scanpy as sc
from benchmark_common import DATA_FILES, load_runs, stage_arguments
from ctxcore.genesig import Regulon
from pyscenic.aucell import aucell as scenic_aucell
from scipy.sparse import csr_matrix

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from src.z_aggregate import run_z_aggregate

MIN_TARGETS = 5


def add_pyscenic_aucell(adata, net, seed):
    expression = pd.DataFrame(
        adata.X.toarray(), index=adata.obs_names, columns=adata.var_names
    )
    expressed = expression.gt(0)
    expression = expression.loc[expressed.any(axis=1), expressed.any(axis=0)]
    prior = net.loc[net["target"].isin(expression.columns) & (net["weight"] > 0)]

    for sign, name, suffix in [(1, "positive", "+"), (-1, "negative", "-")]:
        regulons = []

        for tf, edges in prior.loc[prior["interaction"] == sign].groupby("source"):
            targets = dict(zip(edges["target"], edges["weight"]))

            if len(targets) >= MIN_TARGETS:
                regulons.append(
                    Regulon(
                        name=f"{tf}({suffix})",
                        transcription_factor=tf,
                        gene2weight=targets,
                        gene2occurrence={},
                        context=frozenset(
                            ["activating" if sign == 1 else "repressing"]
                        ),
                    )
                )

        if not regulons:
            print(f"Skipping AUCell ({suffix}): no sets with {MIN_TARGETS} targets.")
            continue

        scores = scenic_aucell(
            expression,
            regulons,
            auc_threshold=0.05,
            noweights=False,
            normalize=False,
            seed=seed,
            num_workers=1,
        )

        scores = scores.rename(
            columns={r.name: r.transcription_factor for r in regulons}
        )

        # Activation-oriented scores: +AUC(+) and -AUC(-); ROC flips for inhibition.
        adata.obsm[f"score_aucell_{name}"] = (sign * scores).reindex(adata.obs_names)


def score_simulation(data_dir, params, is_noisy_prior):
    data_dir = Path(data_dir)
    expression = pd.read_csv(
        data_dir / params["output_exp_file"], sep="\t", index_col=0
    )

    adata = sc.AnnData(
        X=csr_matrix(expression.to_numpy()),
        obs=pd.DataFrame(index=expression.index),
        var=pd.DataFrame(index=expression.columns),
    )

    adata.obs["group"] = "A"
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)

    prior_key = "output_noisy_prior_file" if is_noisy_prior else "output_prior_file"
    net = pd.read_csv(data_dir / params[prior_key], sep="\t")

    effect_map = {"upregulates-expression": 1, "downregulates-expression": -1}
    net["interaction"] = net["interaction"].map(effect_map)

    if "weight" not in net.columns:
        net["weight"] = 1.0

    ground_truth = pd.read_csv(
        data_dir / params["output_ground_truth_file"], sep="\t", index_col=0
    )

    scores, _ = run_z_aggregate(adata, net, min_targets=MIN_TARGETS)
    adata.obsm["score_z-aggregate"] = scores.loc[adata.obs_names].reindex(
        sorted(scores.columns), axis=1
    )

    net_dc = net[["source", "target", "weight"]].copy()
    net_dc["weight"] *= net["interaction"]

    for method in (dc.mt.ulm, dc.mt.mlm, dc.mt.zscore):
        method(adata, net_dc, tmin=MIN_TARGETS)

    add_pyscenic_aucell(adata, net, seed=params["random_seed"])

    sc.pp.scale(adata)
    dc.mt.viper(adata, net_dc, tmin=MIN_TARGETS)

    return adata, ground_truth


def score_run(run, root):
    root = Path(root)
    setting = Path(run["experiment"]) / run["setting"]
    data_dir = root / "data" / setting
    destination = root / "scores" / setting

    params = {**run["parameters"], **DATA_FILES}
    adata, _ = score_simulation(data_dir, params, run["use_noisy_prior"])

    scores = {
        key.removeprefix("score_"): table
        for key, table in adata.obsm.items()
        if key.startswith("score_")
    }
    destination.mkdir(parents=True, exist_ok=True)
    for method in ("aucell_positive", "aucell_negative"):
        if method not in scores:
            (destination / f"{method}.parquet").unlink(missing_ok=True)

    for method, table in scores.items():
        table.to_parquet(destination / f"{method}.parquet")

    print(f"Saved {len(scores)} score matrices: {destination}")


def main():
    args = stage_arguments(__doc__).parse_args()

    for run in load_runs(args.config, args.experiment, args.setting):
        score_run(run, args.root)


if __name__ == "__main__":
    main()
