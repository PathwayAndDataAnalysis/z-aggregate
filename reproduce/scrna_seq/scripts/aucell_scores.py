import numpy as np
import pandas as pd
from tqdm.auto import tqdm


def compute_aucell_scores(adata, network, *, min_targets=5, seed=42, batch_size=1000):
    from ctxcore.genesig import GeneSignature
    from pyscenic.aucell import aucell

    if batch_size < 1 or min_targets < 1:
        raise ValueError("batch_size and min_targets must be positive")
    if not adata.obs_names.is_unique or not adata.var_names.is_unique:
        raise ValueError("AUCell requires unique cell and gene identifiers")

    prior = network.loc[network["target"].isin(adata.var_names)]
    signatures = []
    sets_by_method = {}

    for sign, method in [(1, "AUCELL_positive"), (-1, "AUCELL_negative")]:
        names = {}
        edges = prior.loc[prior["interaction"] == sign]

        for tf, group in edges.groupby("source", sort=True):
            targets = dict.fromkeys(group["target"], 1.0)
            if len(targets) < min_targets:
                continue

            name = f"{method}:{tf}"
            names[name] = tf
            signatures.append(GeneSignature(name=name, gene2weight=targets))

        sets_by_method[method] = (sign, names)

    batches = []
    if signatures:
        starts = range(0, adata.n_obs, batch_size)
        for start in tqdm(starts, desc="AUCell cell batches"):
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
