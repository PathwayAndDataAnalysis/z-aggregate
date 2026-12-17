import argparse
import io
import json
import multiprocessing
import os
import shutil
import time
import warnings
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import numpy as np
import pandas as pd
from common import (
    AUCELL_METHODS,
    DEFAULT_CONFIG,
    DIRECTIONS,
    FILES,
    METHODS,
    SIMULATION_DIR,
    load_runs,
    load_sweep_runs,
    read_config,
    read_ground_truth,
    read_scores,
    write_table,
)


SWEEP_FILES = {
    "mwu": "mwu_tests.parquet",
    "delong": "delong_comparisons.parquet",
    "manifest": "run_manifest.json",
}
THREAD_VARIABLES = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "NUMBA_NUM_THREADS",
)


def simulate_command(args):
    from pipeline import simulate

    for run in load_runs(args.config, args.seed, args.root):
        simulate(run["parameters"], run["data_dir"])
        print(f"Saved data: {run['data_dir']}")


def score_command(args):
    from pipeline import save_scores, score

    for run in load_runs(args.config, args.seed, args.root):
        scores = score(run["data_dir"], run["seed"])
        save_scores(scores, run["score_dir"])
        print(f"Saved {len(scores)} score matrices: {run['score_dir']}")


def stats_command(args):
    from evaluation import run_statistics

    runs = load_runs(args.config, args.seed, args.root)
    for name, table in run_statistics(runs, METHODS).items():
        write_table(table, args.root / "results" / "statistics" / f"{name}.tsv")


def plot_command(args):
    from plotting import plot_counts, plot_pairwise

    statistics = args.root / "results" / "statistics"
    figures = args.root / "results" / "figures"
    by_seed = pd.read_csv(statistics / "performance_summary_by_seed.tsv", sep="\t")
    plot_counts(by_seed, figures / "tf_recovery_counts.svg")
    pairs = pd.read_csv(
        statistics / "z_aggregate_vs_rest" / "pairwise_summary_by_seed.tsv", sep="\t"
    )
    plot_pairwise(pairs, figures / "z_aggregate_vs_rest.svg")


def roc_command(args):
    from evaluation import pooled_roc

    metrics = []
    for run in load_runs(args.config, args.seed, args.root):
        ground_truth = read_ground_truth(run["data_dir"])
        scores = {
            method: table
            for method in METHODS
            if (table := read_scores(run["score_dir"], method)) is not None
        }
        for direction, task, _ in DIRECTIONS:
            rows = pooled_roc(ground_truth, scores, direction)
            metrics += [{"Seed": run["seed"], "Task": task, **row} for row in rows]

    write_table(
        pd.DataFrame(metrics).sort_values(["Seed", "Task", "Method"]),
        args.root / "results" / "metrics" / "roc_metrics.tsv",
    )


def scored_inputs_match(run):
    parameters_file = run["data_dir"] / FILES["parameters"]
    expression_file = run["data_dir"] / FILES["expression"]
    if not (parameters_file.is_file() and expression_file.is_file()):
        return False
    if json.loads(parameters_file.read_text()) != run["parameters"]:
        return False
    score_files = [
        run["score_dir"] / f"{method}.parquet"
        for method in METHODS
        if method not in AUCELL_METHODS
    ]
    made = expression_file.stat().st_mtime
    return all(path.is_file() and path.stat().st_mtime >= made for path in score_files)


def run_sweep_point(run, methods, resume=False, keep_data=False):
    score_dir = run["score_dir"]
    manifest_file = score_dir / SWEEP_FILES["manifest"]
    stat_files = [score_dir / SWEEP_FILES[key] for key in ("mwu", "delong")]
    expected = {"parameters": run["parameters"], "methods": list(methods)}

    if (
        resume
        and manifest_file.is_file()
        and all(path.is_file() for path in stat_files)
        and json.loads(manifest_file.read_text()) == expected
    ):
        return tuple(pd.read_parquet(path) for path in stat_files)

    manifest_file.unlink(missing_ok=True)
    log = io.StringIO()
    with redirect_stdout(log), redirect_stderr(log), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        from evaluation import analyze_run
        from pipeline import save_scores, score, simulate

        if not (run["default"] and scored_inputs_match(run)):
            simulate(run["parameters"], run["data_dir"])
            save_scores(score(run["data_dir"], run["seed"]), score_dir)
        mwu, delong, _ = analyze_run(run, methods, verbose=False)

    if not keep_data and not run["default"]:
        shutil.rmtree(run["data_dir"], ignore_errors=True)
        for method in METHODS:
            (score_dir / f"{method}.parquet").unlink(missing_ok=True)
    mwu.to_parquet(stat_files[0])
    delong.to_parquet(stat_files[1])
    manifest_file.write_text(json.dumps(expected, indent=2))
    return mwu, delong


def write_sweep(sweep, results, methods, out_dir):
    from evaluation import summarize_sweep

    mwu = pd.concat([table for table, _ in results], ignore_index=True)
    delong_tables = [table for _, table in results if not table.empty]
    delong = (
        pd.concat(delong_tables, ignore_index=True)
        if delong_tables
        else pd.DataFrame(columns=["Value"])
    )
    by_seed, summary = summarize_sweep(mwu, delong, methods)

    out_dir.mkdir(parents=True, exist_ok=True)
    mwu.to_parquet(out_dir / SWEEP_FILES["mwu"])
    delong.to_parquet(out_dir / SWEEP_FILES["delong"])
    by_seed.to_csv(out_dir / "performance_by_seed.tsv", sep="\t", index=False)
    summary.to_csv(out_dir / "performance_summary.tsv", sep="\t", index=False)
    print(f"Saved {sweep}: {out_dir}")


def sweeps_command(args):
    if args.jobs < 1:
        raise ValueError("--jobs must be at least 1")
    methods = list(METHODS)
    sweep_runs = load_sweep_runs(args.config, args.sweep, args.seed, args.root)
    points = defaultdict(list)
    for sweep, runs in sweep_runs.items():
        for index, run in enumerate(runs):
            points[run["score_dir"]].append((sweep, index, run))
    n_points = sum(len(waiting) for waiting in points.values())
    n_seeds = len({waiting[0][2]["seed"] for waiting in points.values()})
    print(
        f"{len(sweep_runs)} sweeps, {n_points} sweep points ({n_seeds} seeds per "
        f"value), {len(points)} runs (default-value points share the "
        f"default-parameter runs), {args.jobs} parallel jobs"
    )

    for variable in THREAD_VARIABLES:
        os.environ.setdefault(variable, "1")
    context = multiprocessing.get_context("spawn")

    results = {sweep: [None] * len(runs) for sweep, runs in sweep_runs.items()}
    remaining = {sweep: len(runs) for sweep, runs in sweep_runs.items()}
    start, done = time.monotonic(), 0
    step = max(1, len(points) // 20)

    with ProcessPoolExecutor(max_workers=args.jobs, mp_context=context) as pool:
        futures = {
            pool.submit(
                run_sweep_point, waiting[0][2], methods, args.resume, args.keep_data
            ): waiting
            for waiting in points.values()
        }
        for future in as_completed(futures):
            waiting = futures[future]
            try:
                mwu, delong = future.result()
            except Exception as error:
                for pending in futures:
                    pending.cancel()
                run = waiting[0][2]
                raise RuntimeError(
                    f"Run failed: {run['score_dir']} (seed {run['seed']})"
                ) from error

            done += 1
            if done % step == 0 or done == len(points):
                minutes = (time.monotonic() - start) / 60
                print(f"{done}/{len(points)} runs done ({minutes:.1f} min)")
            for sweep, index, run in waiting:
                tag = {
                    "Sweep": sweep,
                    "Parameter": run["parameter"],
                    "Value": run["value"],
                }
                results[sweep][index] = (mwu.assign(**tag), delong.assign(**tag))
                remaining[sweep] -= 1
                if remaining[sweep] == 0:
                    write_sweep(
                        sweep,
                        results[sweep],
                        methods,
                        args.root / "results" / "sweeps" / sweep,
                    )


def plot_sweeps_command(args):
    from plotting import plot_sweep

    spec = read_config(args.config)
    for sweep in args.sweep or list(spec.get("sweeps", {})):
        path = args.root / "results" / "sweeps" / sweep / "performance_summary.tsv"
        if not path.is_file():
            print(f"Skipping {sweep}: run the sweeps command first ({path} missing)")
            continue
        summary = pd.read_csv(path, sep="\t")
        configured = np.asarray(spec["sweeps"][sweep]["values"], dtype=float)
        listed = np.isclose(summary["Value"].to_numpy(float)[:, None], configured)
        summary = summary.loc[listed.any(axis=1)]
        parameter = summary["Parameter"].iloc[0]
        plot_sweep(
            summary,
            spec["base_parameters"][parameter],
            args.root / "results" / "figures" / f"{sweep}.svg",
        )


def parse_arguments():
    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument("--root", type=Path, default=SIMULATION_DIR)
    shared.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    seeds = argparse.ArgumentParser(add_help=False)
    seeds.add_argument(
        "--seed",
        action="append",
        type=int,
        help="Use only this config seed; repeatable (default: all)",
    )
    select = argparse.ArgumentParser(add_help=False)
    select.add_argument(
        "--sweep", action="append", help="Use only this sweep; repeatable"
    )

    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)
    for name, function, parents, help_text in [
        ("simulate", simulate_command, [shared, seeds], "Generate the replicate data"),
        ("score", score_command, [shared, seeds], "Score every method"),
        ("stats", stats_command, [shared, seeds], "Per-TF MWU and DeLong tests"),
        ("plot", plot_command, [shared], "Per-TF recovery and pairwise figures"),
        (
            "roc",
            roc_command,
            [shared, seeds],
            "Pooled AUROC per method (supplementary)",
        ),
        ("sweeps", sweeps_command, [shared, seeds, select], "Run the parameter sweeps"),
        ("plot-sweeps", plot_sweeps_command, [shared, select], "One figure per sweep"),
    ]:
        command = commands.add_parser(name, parents=parents, help=help_text)
        command.set_defaults(function=function)

    sweeps_parser = commands.choices["sweeps"]
    sweeps_parser.add_argument(
        "--jobs",
        type=int,
        default=max(1, min(16, (os.cpu_count() or 2) - 2)),
        help="Runs executed in parallel",
    )
    sweeps_parser.add_argument(
        "--resume",
        action="store_true",
        help="Reuse finished runs whose saved parameters and methods match",
    )
    sweeps_parser.add_argument(
        "--keep-data",
        action="store_true",
        help="Keep each run's simulated data and score matrices (about 4 MB per run)",
    )
    return parser.parse_args()


if __name__ == "__main__":
    arguments = parse_arguments()
    arguments.function(arguments)
