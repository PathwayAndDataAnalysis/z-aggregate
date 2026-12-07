import os

import numpy as np
import pandas as pd


def generate_prior(
    n_genes: int,
    n_tfs: int,
    total_mu: float,
    total_sigma: float,
    up_probability: float,
    random_seed: int,
) -> pd.DataFrame:
    if n_genes <= 0 or n_tfs <= 0:
        raise ValueError("n_genes and n_tfs must be positive.")
    if total_sigma <= 0:
        raise ValueError("total_sigma must be > 0.")
    if not 0 <= up_probability <= 1:
        raise ValueError("up_probability must be between 0 and 1.")

    rng = np.random.default_rng(random_seed)

    tfs = np.array([f"TF_{i + 1}" for i in range(n_tfs)], dtype=object)
    genes = np.array([f"G_{i + 1}" for i in range(n_genes)], dtype=object)

    rows = []

    total_targets = np.rint(
        rng.lognormal(mean=total_mu, sigma=total_sigma, size=n_tfs)
    ).astype(int)
    total_targets = np.clip(total_targets, 1, n_genes)

    for tf, n_total in zip(tfs, total_targets):
        target_idx = rng.choice(
            n_genes,
            size=n_total,
            replace=False,
        )

        interactions = rng.choice(
            [1, -1],
            size=n_total,
            p=[up_probability, 1.0 - up_probability],
        )

        for gi, interaction in zip(target_idx, interactions):
            row = {
                "source": tf,
                "target": genes[gi],
                "interaction": int(interaction),
            }
            row["weight"] = 1.0
            rows.append(row)

    return pd.DataFrame(rows)


def generate_noisy_prior(
    prior_df: pd.DataFrame,
    n_genes: int,
    prior_noise_percentage: float,
    random_seed: int | None = None,
) -> pd.DataFrame:
    if prior_df.empty:
        raise ValueError("prior_df is empty.")
    if n_genes <= 0:
        raise ValueError("n_genes must be positive.")
    if not 0 <= prior_noise_percentage <= 100:
        raise ValueError("prior_noise_percentage must be in [0, 100].")

    required_cols = {"source", "target", "interaction", "weight"}
    if not required_cols.issubset(prior_df.columns):
        raise ValueError(f"prior_df must contain columns: {required_cols}")

    rng = np.random.default_rng(random_seed)
    noisy = prior_df.copy().reset_index(drop=True)

    if prior_noise_percentage == 0:
        print("Prior noise: 0.00% | replaced edges: 0")
        return noisy

    all_genes = np.array([f"G_{i + 1}" for i in range(n_genes)], dtype=object)

    n_edges = len(noisy)
    n_to_replace = int(round((prior_noise_percentage / 100.0) * n_edges))

    original_targets_by_tf = (
        prior_df.groupby("source")["target"]
        .apply(lambda x: set(x.astype(str)))
        .to_dict()
    )

    blocked_targets_by_tf = {
        tf: set(targets) for tf, targets in original_targets_by_tf.items()
    }

    changed = 0
    selected_idx = rng.permutation(noisy.index.to_numpy())

    for idx in selected_idx:
        if changed >= n_to_replace:
            break

        tf = str(noisy.at[idx, "source"])
        blocked = blocked_targets_by_tf.get(tf, set())

        available = np.array([g for g in all_genes if g not in blocked], dtype=object)
        if available.size == 0:
            continue

        new_target = str(rng.choice(available))
        noisy.at[idx, "target"] = new_target

        blocked_targets_by_tf.setdefault(tf, set()).add(new_target)
        changed += 1

    if changed < n_to_replace:
        print(
            f"Warning: requested {n_to_replace} noisy edges, "
            f"but only replaced {changed}. "
            "Some TFs had no available non-target genes left."
        )

    print(
        f"Prior noise: {prior_noise_percentage:.2f}% | "
        f"requested edges: {n_to_replace} | replaced edges: {changed}"
    )

    return noisy


def generate_ground_truth(
    n_cells: int,
    n_tfs: int,
    ground_truth_active_inactive_prob: float,
    random_seed: int,
) -> pd.DataFrame:
    if n_cells <= 0 or n_tfs <= 0:
        raise ValueError("n_cells and n_tfs must be positive.")

    p = ground_truth_active_inactive_prob
    if not 0.0 <= p <= 0.5:
        raise ValueError("ground_truth_active_inactive_prob must be in [0, 0.5].")

    rng = np.random.default_rng(random_seed)
    gt = rng.choice(
        np.array([1, -1, 0], dtype=np.int8),
        size=(n_cells, n_tfs),
        p=[p, p, 1.0 - 2.0 * p],
    )

    cell_ids = [f"Cell_{i + 1}" for i in range(n_cells)]
    tf_names = [f"TF_{j + 1}" for j in range(n_tfs)]

    return pd.DataFrame(gt, index=cell_ids, columns=tf_names)


def generate_gene_expression(
    n_cells: int,
    n_genes: int,
    tf_effect_factor: float,
    target_libsize: float,
    random_seed: int,
    gene_propensity_sigma: float,
    prior_dfs: pd.DataFrame,
    ground_truth_dfs: pd.DataFrame,
    *,
    gamma_shape_parameter: float = 5.0,
    library_log_sd: float = 0.35,
    mask_probability: float = 0.5,
) -> pd.DataFrame:
    print("Generating gene expression data...")

    if n_cells <= 0 or n_genes <= 0:
        raise ValueError("n_cells and n_genes must be positive.")
    if prior_dfs.empty:
        raise ValueError("prior_df is empty.")
    if ground_truth_dfs.empty:
        raise ValueError("ground_truth_df is empty.")
    if not np.isfinite(gamma_shape_parameter) or gamma_shape_parameter <= 0:
        raise ValueError("gamma_shape_parameter must be finite and > 0.")
    if not np.isfinite(library_log_sd) or library_log_sd < 0:
        raise ValueError("library_log_sd must be finite and >= 0.")

    required_cols = {"source", "target", "interaction", "weight"}
    if not required_cols.issubset(prior_dfs.columns):
        raise ValueError(f"prior_df must contain columns: {required_cols}")

    rng = np.random.default_rng(random_seed)

    cell_ids = [f"Cell_{i + 1}" for i in range(n_cells)]
    gene_names = np.array([f"G_{i + 1}" for i in range(n_genes)], dtype=object)
    tf_names = list(ground_truth_dfs.columns)
    n_tfs = len(tf_names)

    # 1) Generate gene propensities (don't normalize yet)
    gene_prop = rng.lognormal(mean=0, sigma=gene_propensity_sigma, size=n_genes)

    # 2) Initialize rate matrix (Gamma) to create cell-to-cell variability
    gamma_scale = gene_prop / gamma_shape_parameter
    rate_per_gene = rng.gamma(
        shape=gamma_shape_parameter, scale=gamma_scale, size=(n_cells, n_genes)
    )

    # 3) Build TF-target mappings
    gene_index_map = {g: i for i, g in enumerate(gene_names)}
    tf_name_to_idx = {name: i for i, name in enumerate(tf_names)}

    tf_to_up_idx = [[] for _ in range(n_tfs)]
    tf_to_down_idx = [[] for _ in range(n_tfs)]

    tf_to_up_weights = [[] for _ in range(n_tfs)]
    tf_to_down_weights = [[] for _ in range(n_tfs)]

    prior_tf = prior_dfs["source"].to_numpy()
    prior_target = prior_dfs["target"].to_numpy()
    prior_dir = prior_dfs["interaction"].to_numpy()
    prior_w = prior_dfs["weight"].to_numpy()

    for tf, tgt, direction, w in zip(prior_tf, prior_target, prior_dir, prior_w):
        gi = gene_index_map.get(tgt, None)
        ti = tf_name_to_idx.get(tf, None)
        if gi is None or ti is None:
            continue

        if direction == 1:
            tf_to_up_idx[ti].append(gi)
            tf_to_up_weights[ti].append(w)
        elif direction == -1:
            tf_to_down_idx[ti].append(gi)
            tf_to_down_weights[ti].append(w)

    # 4) Apply regulatory effects
    gt_states = ground_truth_dfs.to_numpy(copy=False)

    for ti in range(n_tfs):
        up_genes = np.array(tf_to_up_idx[ti], dtype=np.int64)
        up_w = np.array(tf_to_up_weights[ti], dtype=np.float64)

        down_genes = np.array(tf_to_down_idx[ti], dtype=np.int64)
        down_w = np.array(tf_to_down_weights[ti], dtype=np.float64)

        if up_genes.size == 0 and down_genes.size == 0:
            continue

        states = gt_states[:, ti]
        act_cells = np.where(states == 1)[0]
        inact_cells = np.where(states == -1)[0]

        if up_genes.size > 0:
            up_multipliers = 1 + (tf_effect_factor * up_w)
        if down_genes.size > 0:
            down_multipliers = 1 + (tf_effect_factor * down_w)

        if act_cells.size > 0:
            if up_genes.size > 0:
                rate_per_gene[np.ix_(act_cells, up_genes)] *= up_multipliers
            if down_genes.size > 0:
                rate_per_gene[np.ix_(act_cells, down_genes)] /= down_multipliers

        if inact_cells.size > 0:
            if up_genes.size > 0:
                rate_per_gene[np.ix_(inact_cells, up_genes)] /= up_multipliers
            if down_genes.size > 0:
                rate_per_gene[np.ix_(inact_cells, down_genes)] *= down_multipliers

    # 5) Normalize within cell
    cell_totals = rate_per_gene.sum(axis=1, keepdims=True)
    cell_totals = np.where(cell_totals == 0, 1, cell_totals)
    rate_per_gene = rate_per_gene / cell_totals

    # 6) Scale to library size
    libsize = rng.lognormal(
        mean=np.log(target_libsize), sigma=library_log_sd, size=n_cells
    )
    mean_mat = rate_per_gene * libsize[:, None]

    # 7) Gamma-Poisson / Poisson sampling
    expr_counts = rng.poisson(mean_mat).astype(np.int64)

    # 8) Dropout: uniformly mask cell–gene entries.
    flat_counts = expr_counts.ravel()
    mask_positions = rng.choice(
        flat_counts.size, size=int(flat_counts.size * mask_probability), replace=False
    )
    flat_counts[mask_positions] = 0

    print(f"Masked {mask_positions.size:,} of {flat_counts.size:,} entries.")
    print(f"Zero percentage after dropout: {100 * (expr_counts == 0).mean():.2f}%")

    expr = pd.DataFrame(expr_counts, index=cell_ids, columns=gene_names)
    expr.clip(lower=0.0, inplace=True)

    return expr


def generate_simulation(params):
    # STEP 1. Generate Prior
    prior_df = generate_prior(
        n_genes=params["n_genes"],
        n_tfs=params["n_tfs"],
        total_mu=2.0,
        total_sigma=1.5,
        up_probability=params["up_probability"],
        random_seed=params["random_seed"],
    )

    # STEP 2. Generate Noisy Prior
    noisy_prior_df = generate_noisy_prior(
        prior_df=prior_df,
        n_genes=params["n_genes"],
        prior_noise_percentage=params["prior_noise_percentage"],
        random_seed=params["random_seed"],
    )

    # STEP 3. Generate Ground Truth
    ground_truth_df = generate_ground_truth(
        n_cells=params["n_cells"],
        n_tfs=params["n_tfs"],
        ground_truth_active_inactive_prob=params["ground_truth_active_inactive_prob"],
        random_seed=params["random_seed"],
    )

    # STEP 4. Generate Gene Expression Data
    gene_exp = generate_gene_expression(
        n_cells=params["n_cells"],
        n_genes=params["n_genes"],
        tf_effect_factor=params["tf_effect_factor"],
        random_seed=params["random_seed"],
        target_libsize=params["target_libsize"],
        gene_propensity_sigma=params["gene_propensity_sigma"],
        prior_dfs=prior_df,
        ground_truth_dfs=ground_truth_df,
        gamma_shape_parameter=params.get("gamma_shape_parameter", 13.0),
        library_log_sd=params.get("library_log_sd", 0.50),
        mask_probability=params.get("mask_probability", 0.5),
    )

    interaction_map = {1: "upregulates-expression", -1: "downregulates-expression"}

    prior_save_df = prior_df.copy()
    prior_save_df["interaction"] = prior_save_df["interaction"].map(interaction_map)

    noisy_prior_save_df = noisy_prior_df.copy()
    noisy_prior_save_df["interaction"] = noisy_prior_save_df["interaction"].map(
        interaction_map
    )

    os.makedirs(params["output_dir"], exist_ok=True)
    prior_save_df.to_csv(
        f"{params['output_dir']}/{params['output_prior_file']}",
        sep="\t",
        index=False,
        header=True,
    )
    noisy_prior_save_df.to_csv(
        f"{params['output_dir']}/{params['output_noisy_prior_file']}",
        sep="\t",
        index=False,
        header=True,
    )
    ground_truth_df.to_csv(
        f"{params['output_dir']}/{params['output_ground_truth_file']}",
        sep="\t",
        index=True,
    )
    gene_exp.to_csv(
        f"{params['output_dir']}/{params['output_exp_file']}", sep="\t", index=True
    )

    print("All files saved to:", params["output_dir"])


def main():
    from benchmark_common import DATA_FILES, load_runs, stage_arguments

    args = stage_arguments(__doc__).parse_args()

    for run in load_runs(args.config, args.experiment, args.setting):
        destination = args.root / "data" / run["experiment"] / run["setting"]
        params = {
            **run["parameters"],
            **DATA_FILES,
            "output_dir": str(destination.resolve()),
        }
        generate_simulation(params)

        print(f"Saved data: {destination}")


if __name__ == "__main__":
    main()
