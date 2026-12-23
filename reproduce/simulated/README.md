# Simulated benchmark with log-normal edge effects

This benchmark extends [../simulated](../simulated). It runs replicate
simulations at fixed parameters and repeats them across the same one-at-a-time
parameter sweeps (see [Parameter sweeps](#parameter-sweeps)). These things
change:

1. **Edge effect factor.** Instead of one fixed `f` for every TF (Eq. 19),
   every (TF, target) edge `e` draws its own factor `f_e ~ LogNormal(μ, σ)`.
   The target is scaled by `1 + f_e` in cells where the TF is activated and by
   `1 / (1 + f_e)` where it is inhibited (reversed for repressed targets). Many
   edges get small effects, and one TF's targets respond unequally, which makes
   recovery harder.
2. **Evaluation.** Methods are compared per TF with the Mann–Whitney U and
   DeLong tests used for the real scRNA-seq benchmark
   ([evaluation.py](../scrna_seq/scripts/evaluation.py)),
   not by pooled cell–TF AUROC.
3. **Prior noise (optional).** Methods score with a prior in which
   `prior_noise_percentage` of the edges point to a random non-target gene.
   Expression always follows the clean prior. The configured 0% scores with an
   exact copy of the clean prior.
4. **Regulon-size threshold.** Every method scores only TFs with at least 5
   targets in the (noisy) prior (`MIN_TARGETS` in `pipeline.py`,
   decoupler's default `tmin`). AUCell(+) and AUCell(−) then score each kept
   TF's targets of their own sign, as in the real benchmark.
5. **Control cells.** `n_control_cells` extra cells have every TF in state 0,
   so no effect factor touches them. As in the real scRNA-seq benchmark, each
   TF's perturbed cells are compared with these control cells.

## Run

From the repository root, install the environment with `uv sync --locked`.
Then open [01_run_sim_benchmark.ipynb](01_run_sim_benchmark.ipynb)
with the project kernel, started in `reproduce/simulated/`, and run all
cells. Each seed takes about 3 seconds.

[02_simulation_distributions.ipynb](02_simulation_distributions.ipynb) draws
the supplementary figures of the simulator's distributions (targets per TF,
gene propensity, Gamma shape, edge effect, library size, and dropout) at the
values of each sweep, with default curves in orange. It needs no benchmark
results and writes `SuppFig_*.svg` to `results/figures/supplementary/` in about
15 seconds.

Every step also runs from the command line through one entry point,
`scripts/benchmark.py <command>`. All commands accept `--config` and `--root`;
those marked * also accept `--seed` (repeatable, default: every config seed).
For example, from `reproduce/simulated/` with the project environment:

```bash
python scripts/benchmark.py simulate --seed 42
```

| Command | Step | Output |
| --- | --- | --- |
| `simulate`* | Generate the replicate data | `data/default_parameters/seed=<s>/` |
| `score`* | Score every method | `scores/default_parameters/seed=<s>/` |
| `stats`* | Per-TF MWU and DeLong tests, z-aggregate against each method | `results/statistics/` |
| `plot` | Per-TF recovery and pairwise figures | `results/figures/tf_recovery_counts.svg`, `z_aggregate_vs_rest.svg` |
| `roc`* | Pooled AUROC per method (supplementary) | `results/metrics/roc_metrics.tsv` |
| `sweeps`* | Parameter sweeps | `results/sweeps/<sweep>/` |
| `plot-sweeps` | One figure per sweep | `results/figures/<sweep>.svg` |

`stats` and `roc` write tables for the selected seeds only. The code is in
`scripts/`:

| Module | Content |
| --- | --- |
| `benchmark.py` | The commands above and the parallel sweep runner |
| `pipeline.py` | Simulation wrapper (log-normal edge factors, control cells) and method scoring |
| `evaluation.py` | Per-TF MWU and DeLong tests, summaries, sweep summaries, pooled AUROC |
| `plotting.py` | Every benchmark figure |
| `distributions.py` | Supplementary figures of the simulator's distributions |
| `common.py` | Config and run loading, file names, method list and colours, directions, plot style, table I/O |
| `simulated_data_generator.py` | Prior, noisy-prior, ground-truth, and expression generators of the fixed-factor benchmark, unchanged |

## Config

[configs/experiments.json](configs/experiments.json) holds the defaults in
`base_parameters`, the replicate seeds in `seeds`, and the parameter sweeps in
`sweeps`. The other parameters
match the defaults of the fixed-factor benchmark. `tf_effect_factor` is
replaced by the log-normal parameters:

| Parameter | Default | Meaning |
| --- | --- | --- |
| `n_control_cells` | `100` | Unperturbed control cells added to the `n_cells` cells with random TF states |
| `tf_effect_log_mu` | `ln 0.25 = -1.386` | Mean of `ln f_e` (median `f_e` = 0.25) |
| `tf_effect_log_sigma` | `0.5` | SD of `ln f_e` (10–90% range of `f_e` about 0.13–0.47) |
| `prior_noise_percentage` | `0.0` | Percentage of prior edges rewired to a random non-target gene before scoring (0 = clean prior) |

The log-normal defaults were chosen from the fixed-factor data at seed 42
(clean prior, TFs with at least five targets). With `f = 0.1`, methods
recovered 13–20 of 62 testable TFs; with `f = 0.5`, nearly all of them; with
`f = 1`, all of them. The log-normal centres the factors on that transition.

## How the data are generated

`pipeline.py` calls `generate_prior`, `generate_ground_truth`, and
`generate_gene_expression` from `simulated_data_generator.py` without
changing them. The generator computes multipliers as
`1 + tf_effect_factor × edge weight`. The wrapper passes `tf_effect_factor = 1`
and a copy of the prior whose edge weights are `f_e`, which applies exactly
`1 + f_e`. The prior saved for scoring keeps uniform weights, so methods never
see `f_e`. The factors come from a separate random stream, so the prior, ground
truth, and other random draws match the fixed-factor generator for the same
seed.

Before generating expression, the wrapper appends `n_control_cells` rows with
every TF in state 0 (`Control_1`, `Control_2`, …) to the ground truth. The
generator multiplies or divides a target only in cells where its TF is in
state +1 or −1, so control cells keep their baseline rates; every other cell is
scaled by the TFs it has perturbed. Control cells are saved in
`simulated_ground_truth.tsv` and `simulated_scRNASeq.tsv` with the other cells.

`generate_noisy_prior` (also unchanged) then rewires `prior_noise_percentage`
of the prior's edges, each to a gene that is not already a target of that TF.
Expression follows the clean prior; the methods score with
`simulated_noisy_prior_network.tsv`. With the percentage set to 0, the noisy
prior is an exact copy of the clean one.

Each run also saves `simulated_edge_effect_factors.tsv` with the true `f_e` of
every clean-prior edge, and `simulated_tf_effect_factors.tsv` with the mean and
median `f_e` and the clean-prior target counts of every TF.

## Statistics

One seed and one direction play the role of one perturbation dataset:

- **activated:** cells in state +1 for the TF vs. the control cells
- **inhibited:** cells in state −1 for the TF vs. the control cells

The control group is the same set of control cells for every TF, as in the real
benchmark; other cells are left out. Everything else follows the real
benchmark and reuses its functions from
[stat_tests.py](../scrna_seq/scripts/stat_tests.py):

- **Mann–Whitney U.** One-sided in the expected direction, per TF and method.
  BH adjustment across TFs, separately for each method within each dataset.
  A TF is recovered when the adjusted p-value is at most 0.1.
- **DeLong.** For each TF, methods are ranked by ROC AUC on the cells that every
  available method scored. If the top method passes MWU, DeLong's test compares
  it with the runner-up. An AUCell runner-up behind an AUCell winner is skipped
  in favour of the next non-AUCell method. BH adjustment across TFs within each
  dataset, at 0.1. A method's *best count* is the number of TFs where it ranks
  first and differs significantly from the runner-up.

Every method scores only TFs with at least `MIN_TARGETS = 5` targets in the
(noisy) prior. AUCell scores separate signed regulons, as in the real benchmark
([scoring.py](../scrna_seq/scripts/scoring.py)): AUCell(+) scores the kept TFs
with at least one up target and AUCell(−) those with at least one down target,
so each is tested on fewer TFs than the other methods. Compare `MWU_Tests`
before comparing counts.
DeLong compares methods only on TFs that at least two methods scored.

| File in `results/statistics/` | Content |
| --- | --- |
| `mwu_tests.tsv` | One row per seed, direction, TF, and method, with the TF's `Mean_Effect_Factor` |
| `delong_comparisons.tsv` | One row per seed, direction, and TF with a DeLong comparison |
| `performance_summary_by_seed.tsv` | Counts per seed, direction, and method |
| `performance_summary.tsv` | Mean, SD, and total of the counts across seeds; `both` adds the two directions |
| `z_aggregate_vs_rest/pairwise_delong.tsv` | z-aggregate against each other method: one row per seed, direction, TF, and method |
| `z_aggregate_vs_rest/pairwise_summary_by_seed.tsv` | Wins, ties, and losses of z-aggregate per seed, direction, and method |
| `z_aggregate_vs_rest/pairwise_summary.tsv` | Mean, SD, and total of those counts across seeds, with mean AUROCs |

**z-aggregate against each method.** As in the real benchmark, DeLong's test
compares z-aggregate with each other method for every TF where either of the
two passes MWU, on the cells both scored. BH adjustment across TFs within each
dataset and method, at 0.1.

Seven methods are compared: the six of the real scRNA-seq benchmark
(z-aggregate, VIPER, ULM, zscore, AUCell(+), and AUCell(−)) plus MLM from the
previous simulated benchmark. MLM, like ULM and zscore, runs on log-normalized
expression with the same `MIN_TARGETS` threshold.

## Parameter sweeps

The `sweeps` command repeats the benchmark while one parameter of `base_parameters`
changes and the others keep their defaults. The sweeps are those of the
previous simulated benchmark, except that the fixed TF effect factor `f` is
replaced by the median (`tf_effect_log_mu`) and spread (`tf_effect_log_sigma`)
of the per-edge factors, and the library-size spread covers a wider range:

| Sweep | Parameter | Values |
| --- | --- | --- |
| `gene_propensity` | `gene_propensity_sigma` | 1, 1.5, 2, 2.5, 3 |
| `gamma_shape` | `gamma_shape_parameter` | 2, 6, 10, 14, 18 |
| `tf_effect_mu` | `tf_effect_log_mu` | ln 0.075, ln 0.1, ln 0.15, ln 0.25, ln 0.5 |
| `tf_effect_sigma` | `tf_effect_log_sigma` | 0.125, 0.25, 0.5, 1, 2 |
| `library_size` | `target_libsize` | 10², 10³, 10⁴, 10⁵, 10⁶ |
| `library_log_sd` | `library_log_sd` | 0.125, 0.25, 0.5, 1, 2 |
| `mask_probability` | `mask_probability` | 0, 0.25, 0.5, 0.75, 0.95 |
| `prior_noise` | `prior_noise_percentage` | 0, 10, 20, 30, 40 |

Each edge multiplies (or divides) its target's rate by `1 + f_e`, so a median
factor of 0.075 is a 7.5% change. The `tf_effect_mu` values put the median factor
`exp(μ)` between 0.075 and 0.5 around the default 0.25, with `tf_effect_log_sigma`
at its default. `tf_effect_sigma` keeps the median at 0.25 and varies the spread
of `ln f_e`: at σ = 0.125 the 10–90% range of `f_e` is 0.21–0.29, close to the
fixed `f` of the previous benchmark, and σ = 2 puts the 10–90% range of `f_e` at 0.02–3.2.
Because the median is fixed, a larger σ also raises the mean factor
(`exp(μ + σ²/2)`). The values double from 0.125 to 2, so its
x-axis is on a log scale. The `library_log_sd` values double from 0.125 to 2 (the
SD of log library size; at σ = 2, 95% of library sizes lie within about 50-fold
of the median), so its x-axis, like that of `library_size`, is
on a log scale. `plot-sweeps` plots only the values listed in the config, so results of
earlier runs with more values still plot as configured.
Every value runs on all seeds in `seeds`, so counts are paired across values.
Each run is simulated, scored, and tested exactly like the main benchmark.
A sweep point at the default value is the default-parameter run of that seed
itself, stored in `data/default_parameters/` and `scores/default_parameters/`,
so every sweep shares it, it is computed once, and its counts are exactly those
of the main results. It reuses the data and scores of `simulate` and `score` when
they were made with the same parameters, and its files are never deleted. Runs
are independent and execute in parallel (`--jobs`, default: all but two CPU
cores, at most 16); 30 seeds take a few minutes.

`sweeps` accepts `--sweep` and `--seed` (both repeatable), `--jobs`,
`--resume` (reuse finished runs whose parameters and methods match), and
`--keep-data`. By default only each run's test tables and parameter manifest
are kept, under `scores/sweeps/<parameter>=<value>/seed=<s>/`; the
simulated data and score matrices (about 4 MB per run) are deleted, except for
the shared default-parameter runs.

| File in `results/sweeps/<sweep>/` | Content |
| --- | --- |
| `performance_by_seed.tsv` | Counts per value, seed, direction, and method |
| `performance_summary.tsv` | Mean, SD, and 95% CI of the counts across seeds |
| `mwu_tests.parquet` | All MWU rows, with `Value` |
| `delong_comparisons.parquet` | All DeLong rows, with `Value` |

`plot-sweeps` draws one figure per sweep: the number of TFs each method
recovers (MWU, BH ≤ 0.1) against the parameter value, as the mean across seeds
for activated and inhibited TFs on a shared y-axis (95% CIs are in
`performance_summary.tsv`).
The dashed line ("Average number of TFs in analysis") is the mean across seeds
of the number of TFs that enter the MWU test: TFs with at least two perturbed cells and two finite scores per
class, the most a method can recover. It is taken from the non-AUCell methods,
because each AUCell variant scores only TFs with targets of its sign and so
tests fewer. Inhibited TFs are on the left and activated TFs on the right, each
named below its panel, and the grey band marks the default value. Sweeps report MWU recovery counts instead of
the pooled ROC AUCs of the previous benchmark.
