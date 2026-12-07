import argparse
import json
from pathlib import Path

SIMULATION_DIR = Path(__file__).resolve().parents[1]
DATA_FILES = {
    "output_exp_file": "simulated_scRNASeq.tsv",
    "output_prior_file": "simulated_prior_network.tsv",
    "output_noisy_prior_file": "simulated_noisy_prior_network.tsv",
    "output_ground_truth_file": "simulated_ground_truth.tsv",
}


def load_runs(config, experiments=None, settings=None):
    spec = json.loads(Path(config).read_text())
    base = spec["base_parameters"]
    available = spec["experiments"]
    selected_experiments = set(experiments or ())
    selected_settings = set(settings or ())
    unknown_experiments = selected_experiments - available.keys()
    if unknown_experiments:
        raise ValueError(f"Unknown experiment: {unknown_experiments}")

    runs = []
    for experiment, definition in available.items():
        if selected_experiments and experiment not in selected_experiments:
            continue

        parameter = definition["parameter"]
        defaults = {**base, **definition["overrides"]}
        for value in definition["values"]:
            params = {**defaults, parameter: value}
            setting = f"{parameter}={value:g}_seed={params['random_seed']}"
            if selected_settings and setting not in selected_settings:
                continue

            runs.append(
                {
                    "experiment": experiment,
                    "setting": setting,
                    "parameter": parameter,
                    "reference_value": base.get(parameter),
                    "use_noisy_prior": definition["use_noisy_prior"],
                    "parameters": params,
                }
            )

    if not runs:
        raise ValueError("No simulation settings selected")
    if selected_settings - {run["setting"] for run in runs}:
        raise ValueError("Requested setting was not found in the selected experiments")

    return runs


def stage_arguments(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--root", type=Path, default=SIMULATION_DIR)
    parser.add_argument(
        "--config", type=Path, default=SIMULATION_DIR / "configs/experiments.json"
    )
    parser.add_argument(
        "--experiment", action="append", help="Select an experiment; repeatable"
    )
    parser.add_argument(
        "--setting", action="append", help="Select a setting directory name; repeatable"
    )

    return parser
