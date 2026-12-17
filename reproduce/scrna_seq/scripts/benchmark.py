import argparse
import os
import sys

if sys.argv[1:3] == ["scenic", "infer"]:
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")

import matplotlib  # noqa: E402

matplotlib.use("Agg")

ANALYSES = ["methods", "weights", "priors"]
SCORING_STAGES = ["z-aggregate", "decoupler", "aucell"]


def download_command(args) -> None:
    from common import DATASETS, ensure_datasets

    ensure_datasets(DATASETS if args.datasets is None else args.datasets)


def score_command(args) -> None:
    from scoring import score_datasets

    score_datasets(args.datasets, args.stages)


def evaluate_command(args) -> None:
    import evaluation
    from plotting import ROCComparison

    comparisons = {
        "methods": evaluation.compare_methods,
        "weights": evaluation.compare_weights,
        "priors": evaluation.compare_priors,
    }
    for analysis in args.analyses:
        comparisons[analysis](args.datasets, ROCComparison(analysis, args.jobs))


def scenic_command(args) -> None:
    if args.stage == "infer":
        from scenic import run_inference

        run_inference(args.datasets, rerun=args.rerun)
    elif args.stage == "stats":
        from evaluation import compare_scenic

        compare_scenic(args.datasets)
    else:
        from plotting import plot_scenic_roc

        plot_scenic_roc(args.datasets, jobs=args.jobs)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Single-cell benchmark.")
    commands = parser.add_subparsers(dest="command", required=True)
    datasets = argparse.ArgumentParser(add_help=False)
    datasets.add_argument("--datasets", nargs="+", help="Dataset names (default: all).")
    jobs = argparse.ArgumentParser(add_help=False)
    jobs.add_argument(
        "--jobs",
        type=int,
        default=min(8, os.cpu_count() or 1),
        help="Processes that save ROC figures (default: %(default)s; 1: none).",
    )

    commands.add_parser(
        "download", parents=[datasets], help="Download missing datasets."
    ).set_defaults(run=download_command)

    score = commands.add_parser("score", parents=[datasets], help="Score datasets.")
    score.add_argument(
        "--stages", nargs="+", choices=SCORING_STAGES, default=SCORING_STAGES
    )
    score.set_defaults(run=score_command)

    evaluate = commands.add_parser(
        "evaluate",
        parents=[datasets, jobs],
        help="MWU and DeLong tests and per-TF ROC curves.",
    )
    evaluate.add_argument(
        "analyses",
        nargs="*",
        choices=ANALYSES,
        metavar="analysis",
        help=f"Any of {', '.join(ANALYSES)} (default: all).",
    )
    evaluate.set_defaults(run=evaluate_command)

    scenic = commands.add_parser(
        "scenic",
        parents=[datasets, jobs],
        help="SCENIC inference, tests and ROC curves.",
    )
    scenic.add_argument("stage", choices=["infer", "stats", "roc"])
    scenic.add_argument(
        "--rerun", action="store_true", help="Rerun inference even if outputs exist."
    )
    scenic.set_defaults(run=scenic_command)

    args = parser.parse_args(argv)
    if getattr(args, "analyses", None) == []:
        args.analyses = ANALYSES
    args.run(args)


if __name__ == "__main__":
    main()
