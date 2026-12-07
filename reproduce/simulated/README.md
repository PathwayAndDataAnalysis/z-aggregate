# Simulated benchmark

## Setup

Install the project environment from the repository root.

```bash
uv sync --locked
```

The locked environment includes the pySCENIC dependencies used for AUCell.

## Run

Open the [benchmark notebook](01_run_benchmark.ipynb) with the project Python
kernel. Start the kernel in `reproduce/simulated/` so it can find the config
and scripts relative to its working directory. Run all cells to generate data,
score TF activity, and plot the per-setting ROC curves and AUROC sweeps.

In the setup cell, leave `experiments = []` to run every sweep or set
`experiments = ["prior_noise"]` to run only the prior noise sweep. The stage
scripts also accept `--experiment`, `--setting`, `--config`, and `--root`.

The config stores the defaults in `base_parameters` and the values to test in
each experiment's `values` list. The configured sweeps vary one parameter at
a time using seed 42. [Experiment config](configs/experiments.json)

| Experiment | Config parameter | Meaning |
| --- | --- | --- |
| `gene_propensity` | `gene_propensity_sigma` | SD of gene log-propensity |
| `gamma_shape` | `gamma_shape_parameter` | Gamma shape for cell-to-cell variability |
| `tf_effect` | `tf_effect_factor` | Strength of the simulated TF effect |
| `library_size` | `target_libsize` | Median of the pre-mask library-size distribution |
| `library_log_sd` | `library_log_sd` | SD of log library size |
| `prior_noise` | `prior_noise_percentage` | Percentage of prior edges requested for replacement |
| `mask_probability` | `mask_probability` | Fraction of cell–gene entries selected for technical dropout |

The seven methods are z-aggregate, VIPER, ULM, zscore, MLM, AUCell(+), and AUCell(-).

After changing simulation settings, rerun all stages in order. To refresh figures
for an existing run, run the plotting stage using the saved scores and ground
truth.

## Outputs

Paths are relative to `reproduce/simulated/`.

```text
data/<experiment>/<setting>/       Simulated counts, ground truth, and prior TSVs
scores/<experiment>/<setting>/     Per-method score Parquet files
results/roc/<experiment>/          Per-setting ROC curves (SVG)
results/auroc/<experiment>.svg     AUROC by parameter value
results/metrics/roc_metrics.tsv    AUROCs and evaluation counts
```

## Interpretation

- Expression uses the clean prior. The prior noise sweep uses the perturbed
  prior for scoring.
- Technical dropout sets a fraction of all cell–gene entries to zero, sampled
  uniformly without replacement after count sampling. The default fraction is
  0.5. The observed zero fraction also includes zeros from count sampling.
- AUROCs pool cell–TF pairs, separately for activation and inhibition.
- Method coverage can differ. Compare `N_Cells`, `N_TFs`, `N_Pos`, and `N_Neg`
  before interpreting AUROC differences.

Scoring and plotting details are in [scripts/run_methods.py](scripts/run_methods.py)
and [scripts/roc_plots.py](scripts/roc_plots.py).
