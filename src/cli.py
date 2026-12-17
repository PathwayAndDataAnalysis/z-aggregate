import argparse
import logging
from pathlib import Path

from reproduce.scrna_seq.scripts.score_names import method_identifier
from src.preprocessing import (
    read_adata_file,
    preprocess_adata,
    read_prior_network_file,
    compute_network_weights,
)
from src.WeightType import WeightType
from src.z_aggregate import run_z_aggregate


def main():
    parser = argparse.ArgumentParser(
        description="Z-Aggregate: TF Activity Prediction CLI"
    )

    parser.add_argument(
        "-ds",
        "--dataset",
        required=True,
        help="Path to expression data (h5ad, csv, txt)",
    )
    parser.add_argument(
        "-p",
        "--prior-type",
        required=True,
        help=(
            "Type of prior network (e.g., 'causalpath', 'collectri', "
            "'dorothea', 'ensemble', or 'file_path')"
        ),
    )
    parser.add_argument("-o", "--output", required=True, help="Output directory")

    parser.add_argument(
        "--min-targets", type=int, default=5, help="Minimum targets per TF"
    )

    preprocess_group = parser.add_mutually_exclusive_group()
    preprocess_group.add_argument(
        "--default-preprocess",
        dest="preprocess_mode",
        action="store_const",
        const="default",
        help="Apply adaptive default preprocessing (the default behavior).",
    )
    preprocess_group.add_argument(
        "--custom-preprocess",
        dest="preprocess_mode",
        action="store_const",
        const="custom",
        help="Apply preprocessing with explicitly supplied QC thresholds.",
    )
    preprocess_group.add_argument(
        "--no-preprocess",
        dest="preprocess_mode",
        action="store_const",
        const="none",
        help="Skip preprocessing.",
    )
    parser.set_defaults(preprocess_mode="default")

    parser.add_argument("--min-genes", type=int, help="Minimum genes per cell")
    parser.add_argument("--min-cells", type=int, help="Minimum cells per gene")
    parser.add_argument(
        "--max-mt-pct", type=float, help="Maximum mitochondrial percentage"
    )

    parser.add_argument(
        "--weight-type",
        choices=[w.value for w in WeightType],
        default=WeightType.UNIFORM.value,
        help="Weighting strategy",
    )
    parser.add_argument(
        "--n-jobs",
        type=int,
        default=None,
        help=(
            "Parallel workers for correlation weights "
            "(default: all available CPU cores)"
        ),
    )

    parser.add_argument(
        "--output-format",
        choices=["tsv", "csv", "parquet", "h5ad", "both", "all"],
        default="both",
        help="Output format; 'both' writes TSV and H5AD, 'all' writes every format.",
    )
    parser.add_argument(
        "--return-pvalues",
        action="store_true",
        help="Compute and save p-values alongside activity scores.",
    )
    parser.add_argument(
        "-v", "--verbose", action="store_true", help="Increase output verbosity"
    )

    args = parser.parse_args()

    if args.n_jobs is not None and args.n_jobs < 1:
        parser.error("--n-jobs must be a positive integer")

    custom_qc_values = (args.min_genes, args.min_cells, args.max_mt_pct)
    if args.preprocess_mode == "custom" and any(
        value is None for value in custom_qc_values
    ):
        parser.error(
            "--custom-preprocess requires --min-genes, --min-cells, and --max-mt-pct."
        )
    if args.preprocess_mode != "custom" and any(
        value is not None for value in custom_qc_values
    ):
        parser.error(
            "--min-genes, --min-cells, and --max-mt-pct can only be used with "
            "--custom-preprocess."
        )

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    logging.getLogger("matplotlib").setLevel(logging.WARNING)
    logging.getLogger("h5py").setLevel(logging.WARNING)
    logging.getLogger("numba").setLevel(logging.WARNING)

    # 1. Load Data
    adata = read_adata_file(args.dataset)

    # 2. Preprocess
    if args.preprocess_mode == "default":
        adata = preprocess_adata(adata, do_scale=False)
    elif args.preprocess_mode == "custom":
        adata = preprocess_adata(
            adata,
            do_scale=False,
            min_genes=args.min_genes,
            min_cells=args.min_cells,
            max_mt_pct=args.max_mt_pct,
        )

    # 3. Load & Weight Network
    priors = read_prior_network_file(args.prior_type)

    # 3.1 Filter to TFs with sufficient targets
    prior_fltd = priors[priors["target"].isin(set(adata.var_names))].copy()
    source_counts = prior_fltd["source"].value_counts()
    valid_sources = source_counts[source_counts >= args.min_targets].index
    prior_fltd = prior_fltd[prior_fltd["source"].isin(valid_sources)].reset_index(
        drop=True
    )

    # 3.2 Compute weights
    prior_fltd_wgtd = compute_network_weights(
        adata,
        prior_fltd,
        weight_type=WeightType(args.weight_type),
        n_jobs=args.n_jobs,
    )

    # 4. Run Algorithm
    scores, pvalues = run_z_aggregate(
        adata,
        prior_fltd_wgtd,
        min_targets=args.min_targets,
        return_pvalues=args.return_pvalues,
    )
    scores.sort_index(axis=1, inplace=True)
    if pvalues is not None:
        pvalues.sort_index(axis=1, inplace=True)

    # 5. Save Results
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    result_prefix = Path(args.dataset).stem
    prior_prefix = (
        Path(args.prior_type).stem
        if args.prior_type
        not in (
            "causalpath",
            "collectri",
            "dorothea",
            "ensemble",
            "file_path",
        )
        else args.prior_type
    )

    weight_prefix = WeightType(args.weight_type).name
    score_identifier = method_identifier("z-aggregate", prior_prefix, weight_prefix)
    stem = f"{result_prefix}_{score_identifier}"

    table_formats = {
        "tsv": ["tsv"],
        "csv": ["csv"],
        "parquet": ["parquet"],
        "both": ["tsv"],
        "all": ["tsv", "csv", "parquet"],
    }.get(args.output_format, [])

    for format_to_write in table_formats:
        sep = "\t" if format_to_write == "tsv" else ","
        scores_file_name = out_dir / f"{stem}.{format_to_write}"

        if format_to_write == "parquet":
            scores.to_parquet(scores_file_name, engine="pyarrow")
        else:
            scores.to_csv(scores_file_name, sep=sep)

        logging.info(
            f"Saved z-aggregate scores "
            f"(cells={scores.shape[0]}, TFs={scores.shape[1]}) "
            f"to {scores_file_name}"
        )

        if pvalues is not None:
            pvalues_file_name = out_dir / f"{stem}_pvalues.{format_to_write}"
            if format_to_write == "parquet":
                pvalues.to_parquet(pvalues_file_name, engine="pyarrow")
            else:
                pvalues.to_csv(pvalues_file_name, sep=sep)

            logging.info(
                f"Saved z-aggregate p-values "
                f"(cells={pvalues.shape[0]}, TFs={pvalues.shape[1]}) "
                f"to {pvalues_file_name}"
            )

    if args.output_format in ("h5ad", "both", "all"):
        adata_out = adata.copy()

        score_key = "z-aggregate_scores"
        adata_out.obsm[score_key] = scores
        stored_keys = [score_key]
        if pvalues is not None:
            pval_key = "z-aggregate_pvalues"
            adata_out.obsm[pval_key] = pvalues
            stored_keys.append(pval_key)

        h5ad_filename = out_dir / f"{stem}_results.h5ad"
        adata_out.write_h5ad(h5ad_filename)

        logging.info(
            f"Saved AnnData object to {h5ad_filename}. "
            f"Added .obsm keys: {', '.join(repr(key) for key in stored_keys)}"
        )


if __name__ == "__main__":
    main()
