import json
import math
import sys
from pathlib import Path

import pandas as pd

SIMULATION_DIR = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = SIMULATION_DIR / "configs" / "experiments.json"

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

FILES = {
    "expression": "simulated_scRNASeq.tsv",
    "prior": "simulated_prior_network.tsv",
    "noisy_prior": "simulated_noisy_prior_network.tsv",
    "ground_truth": "simulated_ground_truth.tsv",
    "tf_effects": "simulated_tf_effect_factors.tsv",
    "edge_effects": "simulated_edge_effect_factors.tsv",
    "parameters": "simulation_parameters.json",
}
INTERACTIONS = {1: "upregulates-expression", -1: "downregulates-expression"}
CONTROL_PREFIX = "Control_"
DEFAULT_RUNS = "default_parameters"
SWEEP_RUNS = "sweeps"

METHODS = {
    "z-aggregate": {"label": "z-aggregate", "color": "#009E73"},
    "viper": {"label": "VIPER", "color": "#D55E00"},
    "ulm": {"label": "ULM", "color": "#0072B2"},
    "mlm": {"label": "MLM", "color": "#777777"},
    "zscore": {"label": "zscore", "color": "#CC79A7"},
    "aucell_positive": {"label": "AUCell(+)", "color": "#9467BD"},
    "aucell_negative": {"label": "AUCell(-)", "color": "#E69F00"},
}
AUCELL_METHODS = frozenset({"aucell_positive", "aucell_negative"})

DIRECTIONS = ((1, "activated", "Activated TFs"), (-1, "inhibited", "Inhibited TFs"))

PLOT_STYLE = {
    "font.family": "DejaVu Sans",
    "font.sans-serif": ["DejaVu Sans"],
    "mathtext.fontset": "dejavusans",
    "font.size": 9,
    "axes.labelsize": 10,
    "axes.linewidth": 0.8,
    "axes.edgecolor": "0.25",
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": "0.8",
    "grid.alpha": 0.3,
    "grid.linewidth": 0.5,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
}


def read_config(config=DEFAULT_CONFIG):
    return json.loads(Path(config).read_text())


def select_seeds(spec, seeds=None):
    available = [int(seed) for seed in spec["seeds"]]
    if len(set(available)) != len(available):
        raise ValueError("Config seeds must be unique")
    selected = [int(seed) for seed in seeds] if seeds else available
    unknown = set(selected) - set(available)
    if unknown:
        raise ValueError(f"Seeds not listed in the config: {sorted(unknown)}")
    return selected


def _run(root, parts, seed, parameters, **extra):
    return {
        **extra,
        "seed": seed,
        "parameters": {**parameters, "random_seed": seed},
        "data_dir": Path(root, "data", *parts, f"seed={seed}"),
        "score_dir": Path(root, "scores", *parts, f"seed={seed}"),
    }


def load_runs(config=DEFAULT_CONFIG, seeds=None, root=SIMULATION_DIR):
    spec = read_config(config)
    return [
        _run(root, [DEFAULT_RUNS], seed, spec["base_parameters"])
        for seed in select_seeds(spec, seeds)
    ]


def setting_name(parameter, value):
    return f"{parameter}={float(value):.6g}"


def load_sweep_runs(
    config=DEFAULT_CONFIG, sweeps=None, seeds=None, root=SIMULATION_DIR
):
    spec = read_config(config)
    available = spec.get("sweeps", {})
    selected = list(sweeps) if sweeps else list(available)
    unknown = set(selected) - set(available)
    if unknown:
        raise ValueError(f"Sweeps not listed in the config: {sorted(unknown)}")

    seeds = select_seeds(spec, seeds)
    base = spec["base_parameters"]
    result, parameters_seen = {}, set()
    for sweep in selected:
        parameter = available[sweep]["parameter"]
        values = [float(value) for value in available[sweep]["values"]]
        if parameter not in base:
            raise ValueError(f"Sweep {sweep}: unknown parameter {parameter}")
        settings = [setting_name(parameter, value) for value in values]
        if len(set(settings)) != len(settings):
            raise ValueError(f"Sweep {sweep}: values must be distinct")
        if parameter in parameters_seen:
            raise ValueError(f"Sweeps share the parameter {parameter}")
        parameters_seen.add(parameter)

        result[sweep] = []
        for value, setting in zip(values, settings):
            default = math.isclose(value, base[parameter], rel_tol=1e-12)
            for seed in seeds:
                parts = [DEFAULT_RUNS] if default else [SWEEP_RUNS, setting]
                parameters = base if default else {**base, parameter: value}
                result[sweep].append(
                    _run(
                        root,
                        parts,
                        seed,
                        parameters,
                        sweep=sweep,
                        parameter=parameter,
                        value=value,
                        default=default,
                    )
                )
    return result


def read_ground_truth(data_dir):
    ground_truth = pd.read_csv(data_dir / FILES["ground_truth"], sep="\t", index_col=0)
    if not ground_truth.index.is_unique or not ground_truth.columns.is_unique:
        raise ValueError(f"Duplicate cell or TF IDs in {data_dir}")
    if not ground_truth.isin([-1, 0, 1]).to_numpy().all():
        raise ValueError("Ground-truth states must be -1, 0, or 1.")
    return ground_truth


def control_cells(ground_truth):
    return ground_truth.index[ground_truth.index.str.startswith(CONTROL_PREFIX)]


def read_scores(score_dir, method):
    path = score_dir / f"{method}.parquet"
    if not path.is_file():
        print(f"Unavailable {score_dir.name} | {method}: missing {path.name}")
        return None

    table = pd.read_parquet(path)
    if not table.index.is_unique or not table.columns.is_unique:
        raise ValueError(f"Duplicate cell or TF IDs in {path}")
    return table


def write_table(table, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, sep="\t", index=False)
    print(f"Saved: {path}")
