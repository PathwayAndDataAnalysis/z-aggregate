# Single-cell benchmark

Compare **z-aggregate, VIPER, ULM, zscore, AUCell(+), and AUCell(-)** using
CausalPath priors and UNIFORM weights. Separate analyses compare z-aggregate
priors and weights.

## Setup and inputs

From the repository root, install the locked reproduction environment:

```bash
uv sync --locked
```

The locked environment includes pySCENIC for both CausalPath AUCell scoring and
the paper's SCENIC comparison. The benchmark uses the shared networks in
the root [`priors/`](../../priors/) directory and the TF-selection tables in
[`common_tfs/`](common_tfs/). No precomputed scores, archives, inference
outputs, or result tables are required.

Missing H5ADs are downloaded from [scPerturb, Zenodo record
13350497](https://zenodo.org/records/13350497). New dataset downloads are checked
against the record's published checksums before installation.
The 13 dataset names and four SCENIC resources are listed explicitly in
`scripts/common.py`.

Generate all main benchmark scores from `reproduce/scrna_seq/`:

```bash
uv run --locked python scripts/benchmark.py score
```

Scoring settings are fixed in `scripts/scoring.py`. Existing score files are
retained; delete a score file to regenerate it. `--stages` runs selected
scoring stages (`z-aggregate`, `decoupler`, `aucell`); for example,
`--stages aucell` generates only AUCell scores from expression and the
CausalPath prior. `--datasets NAME [NAME ...]` scores a subset.

### AUCell generation

- Apply shared adaptive QC, normalize each retained cell to 10,000 total counts,
  and apply `log1p`, without gene scaling.
- Intersect CausalPath targets with the retained expression genes and keep TFs
  with at least five distinct targets, counting both signs, as for the other
  methods. Then split each kept TF's edges by interaction sign; AUCell(+) and
  AUCell(-) score every TF with at least one target of their sign. Give every
  target weight 1.
- Run pySCENIC AUCell with `auc_threshold=0.05`, `noweights=True`,
  `normalize=False`, seed 42, and one worker. All retained expression genes form
  the ranking universe, including genes outside the prior.
- Write positive-target AUCs as `AUCELL_positive`; negate negative-target AUCs
  once when writing `AUCELL_negative`, so both outputs have an activation-oriented
  sign. The latter file contains non-positive values.
- Process 1,000 cells per batch to limit dense expression/ranking memory.
  The fixed seed 42 is reused for each batch. Scores have cells as rows and TFs as
  columns. TFs without targets of a sign have no column in that file; an
  entirely empty sign-specific network produces a zero-column Parquet retaining
  cell IDs.

These settings reproduce the supplied AUCell files exactly (checked on Papalexi,
Tian CRISPRa, Tian CRISPRi, and Wessels).

## Run

Use the project Python environment and set the notebook working directory to
`reproduce/scrna_seq/`. Run notebooks in order:

| Notebook | Action |
| --- | --- |
| `01_run_methods.ipynb` | Download H5AD datasets and generate the main benchmark scores |
| `02_statistics_and_roc.ipynb` | Run method, weight, and prior comparisons (MWU, DeLong and ROC curves), and z-aggregate (uniform weights) against each method (weight) |
| `03_significance_summary_plots.ipynb` | Plot methods UpSet/counts and weight/prior Venn diagrams |
| `04_scenic_pipeline.ipynb` | Infer SCENIC regulons, generate comparison scores, and run MWU/DeLong and ROC analyses |
| `05_create_supplementary_files.ipynb` | Export supplementary tables (needs the results of 02 and 04) |

Notebook 01 downloads the H5AD datasets and runs the main scoring stages.
Notebook 04 downloads the SCENIC reference files when it needs to run inference.
Existing inputs and generated scores are retained. Rerun 02, 03
and 05 after updating the main benchmark scores, and 04 and 05 after updating
SCENIC inputs or scores.

Notebooks 01, 02 and 04 run `scripts/benchmark.py`, which can also be run
directly from `reproduce/scrna_seq/`. Notebooks 03 and 05 call `plotting.py`
and `supplementary.py` directly.

| Command | Action | Notebook |
| --- | --- | --- |
| `download` | Download missing H5AD datasets | 01 |
| `score [--stages ...]` | Generate the main benchmark scores | 01 |
| `evaluate [methods] [weights] [priors]` | MWU and DeLong tests and ROC curves (default: all three) | 02 |
| `scenic {infer,stats,roc} [--rerun]` | SCENIC workflow | 04 |

All commands accept `--datasets NAME [NAME ...]`. Restricted analyses replace
their output tables with the selected datasets.

`evaluate` reads each dataset's labels and score files once for the tests and
the ROC curves. Per-TF ROC figures are saved by worker processes: `--jobs N`
(for `evaluate` and `scenic roc`) sets their number (default: up to 8;
`--jobs 1` saves them in the main process).

The tests and ROC curves need only the perturbation label of each cell that
passes QC. The first run computes these labels from the H5AD file (the slow
step: the whole expression matrix is loaded and filtered) and caches them in
`cache/conditions/<dataset>.<key>.parquet`. Later runs reuse the cache. The
key changes, so the labels are recomputed, when the H5AD file (size or
modification time) or the QC and label-parsing code changes. Delete `cache/`
to force recomputation.

| Module | Contents |
| --- | --- |
| `common.py` | Paths, dataset and benchmark settings, score names, readers, downloads |
| `stat_tests.py` | Mann–Whitney U, Benjamini–Hochberg and DeLong tests (also used by the simulated benchmark) |
| `scoring.py` | z-aggregate, decoupler and AUCell scoring |
| `evaluation.py` | Method, weight, prior and SCENIC comparisons (tests; feeds `evaluate`'s ROC curves) |
| `plotting.py` | ROC curves, significance summary figures and pairwise wins |
| `scenic.py` | SCENIC inference and score loading |
| `supplementary.py` | Supplementary tables |
| `benchmark.py` | Command line |

## Outputs

```text
scores/<dataset>/                    score Parquets
cache/conditions/                    cached QC-filtered perturbation labels
results/methods_comparison/          method statistics/, roc/ and z_aggregate_vs_rest/
results/priors_comparison/           prior statistics/ and roc/
results/weights_comparison/          weight statistics/, roc/ and uniform_vs_rest/
results/significance_summary_plots/  UpSet, count, and Venn SVGs
results/supplementary/               comparison tables
```

## Evaluation

- MWU uses each method's finite scores, with at least two cells per class.
  BH correction is within dataset and method at alpha 0.1.
- DeLong ranks methods on shared finite cells and requires the winner to pass
  its MWU/BH gate. If both leaders are AUCell variants, the comparator is the
  best non-AUCell method. BH correction is within dataset at alpha 0.1.
- Pairwise DeLong compares z-aggregate with each other method, and uniform
  weights with each other weight, for every dataset–TF pair where either of the
  two is MWU-significant, on the cells both scored. BH correction is within
  dataset and alternative at alpha 0.1. `pairwise_summary.tsv` counts wins,
  ties and losses and tests the AUROC differences over TFs (Wilcoxon).
- ROC uses shared finite cells among included methods. Missing coverage is
  reported, not counted as a loss.

These are cell-level comparisons of inferred scores, not biological-replicate
analyses. MWU and paired AUROCs can use different cells. Selected DeLong tests
do not establish overall method superiority.

## SCENIC workflow

Run all cells in `04_scenic_pipeline.ipynb` to reproduce the paper's SCENIC
comparison. The same workflow can run from `reproduce/scrna_seq/`:

```bash
uv run --locked python scripts/benchmark.py scenic infer
uv run --locked python scripts/benchmark.py scenic stats
uv run --locked python scripts/benchmark.py scenic roc
```

Inference downloads missing H5AD datasets from scPerturb. During
inference, it downloads the human hg38 TF list, both v10 cisTarget ranking
databases, and motif annotations from the official
[Aerts lab resources](https://resources.aertslab.org/cistarget/). New ranking
database downloads are verified against their SHA-1 digests. Existing local
inputs are reused.

Together, these commands infer activating and repressing regulons, generate all
five score matrices, run MWU/DeLong comparisons, and generate ROC plots:

| Score ID | Generation |
| --- | --- |
| `SCENIC_default` | AUCell on the inferred regulons |
| `SCENIC_modif-1` | z-aggregate on activating-only SCENIC edges, with inferred weights |
| `SCENIC_modif-2` | z-aggregate on activating and repressing SCENIC edges, with inferred weights |
| `z-aggregate_ensemble_UNIFORM` | z-aggregate on the bundled ensemble prior, with uniform weights |
| `z-aggregate_ensemble_CORRELATION` | z-aggregate on the bundled ensemble prior, with correlation weights |

SCENIC uses unscaled, normalized/log-transformed expression; z-aggregate uses
scaled expression. SCENIC comparison analyses select the `TF(+)` AUCell columns.
The five datasets, four comparisons, and output paths are fixed in
`scripts/scenic.py`. Inference uses seed 42 and one worker.

Existing outputs are kept. Delete the default score or signed prior, or pass
`--rerun`, to rerun inference. When inference runs, both derived SCENIC score variants are refreshed;
existing ensemble-based scores are retained. Comparison configurations without
five usable targets produce a zero-column score table and are omitted from tests.
`scenic infer` processes all five datasets by default; `--datasets` selects
some of them. Resources and settings are fixed in the code.

`results/scenic/inference/<dataset>/` contains `adjacencies.tsv`,
`regulons.pkl`, and `scenic_prior.tsv`. Scores go to `scores/<dataset>/`.
Comparison statistics and plots go to
`results/scenic/SCENIC_default_vs_<comparison>/{statistics,roc}/`.
